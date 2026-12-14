const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');

const source = ['../static/js/model-download.js', '../static/scripts.js']
    .map(file => fs.readFileSync(path.join(__dirname, file), 'utf8')).join('\n');
const jobId = 'c0ffee00-1000-4000-8000-000000000001';
const jobState = (status, extras = {}) => ({
    active: ['queued', 'running'].includes(status), job: { job_id: jobId, prompt: 'Synthetic prompt', status, ...extras },
});
const response = (status, body) => ({
    status, ok: status >= 200 && status < 300, json: async () => body,
});

function client(overrides) {
    const elements = new Map();
    const storage = () => {
        const values = new Map();
        return {
            getItem: key => values.get(key) ?? null,
            setItem: (key, value) => values.set(key, value),
            removeItem: key => values.delete(key),
        };
    };
    const sandbox = vm.createContext({
        document: {
            addEventListener() {},
            createElement() { return {}; },
            getElementById(id) {
                if (!elements.has(id)) {
                    elements.set(id, {
                        style: {}, remove() {},
                        replaceChildren(...options) {
                            this.options = options;
                            this.value = options[0]?.value || '';
                        },
                    });
                }
                return elements.get(id);
            },
        },
        window: { location: { origin: 'http://127.0.0.1:5003' } },
        sessionStorage: storage(), localStorage: storage(), AbortController, AbortSignal, URL, URLSearchParams,
        crypto: webcrypto, setTimeout() {}, clearTimeout() {}, ...overrides,
    });
    vm.runInContext(source + '\ngloballang = "en";', sandbox);
    return sandbox;
}

test('polling backs off during an outage and recovers without submitting a job', async () => {
    const delays = [];
    let checks = 0;
    let recovering = false;
    const sandbox = client({
        setTimeout(callback, ms) { delays.push(ms); },
        async structoPost() { assert.fail('Polling submitted a job'); },
        async fetch(url, { signal }) {
            assert.ok(signal instanceof AbortSignal);
            assert.equal(url, '/generation_current');
            checks++;
            if (!recovering) {
                if (checks === 1) throw new Error('simulated network error');
                return response(503);
            }
            return response(200, jobState(checks === 7 ? 'running' : 'failed'));
        },
    });
    vm.runInContext('trackGenerations = true;', sandbox);
    for (let i = 0; i < 6; i++) await sandbox.refreshGeneration();
    assert.deepEqual(delays, [1000, 2000, 4000, 8000, 16000, 16000]);
    assert.match(sandbox.document.getElementById('progress-text').textContent, /Connection interrupted/);
    assert.equal(sandbox.document.getElementById('generate-button').disabled, true);
    recovering = true;
    await sandbox.refreshGeneration();
    assert.equal(sandbox.document.getElementById('progress-text').textContent, 'Generating model…');
    assert.equal(delays.at(-1), 2000);
    await sandbox.refreshGeneration();
    assert.equal(sandbox.document.getElementById('progress-text').textContent, '');
    assert.match(sandbox.document.getElementById('error-message').textContent, /Generation failed/);
    assert.equal(sandbox.document.getElementById('generate-button').disabled, false);
    assert.equal(delays.at(-1), 15000);
});

test('an older response cannot overwrite the latest generation state', async () => {
    let recoverOld;
    let olderSignal;
    const sandbox = client({
        fetch(url, { signal }) {
            if (recoverOld) return Promise.resolve(response(200, jobState('running')));
            olderSignal = signal;
            return new Promise(resolve => { recoverOld = resolve; });
        },
    });
    vm.runInContext('trackGenerations = true;', sandbox);
    const old = sandbox.refreshGeneration();
    await sandbox.refreshGeneration();
    assert.equal(olderSignal.aborted, true);
    recoverOld(response(200, jobState('queued')));
    await old;
    assert.equal(sandbox.document.getElementById('progress-text').textContent, 'Generating model…');
    assert.equal(sandbox.document.getElementById('generate-button').disabled, true);
});

test('a terminal size rejection explains the limit and unlocks the form in both languages', () => {
    for (const [language, message] of [
        ['ru', 'Модель превышает лимит 64 МиБ. Попробуйте запросить более простую форму.'],
        ['en', 'The model exceeds the 64 MiB limit. Try describing a simpler shape.'],
    ]) {
        const sandbox = client();
        sandbox.document.documentElement = {};
        sandbox.document.querySelector = () => null;
        sandbox.document.getElementById('generator-status').dataset = {};
        sandbox.document.getElementById('account-link').dataset = { authenticated: 'true' };
        sandbox.language = language;
        vm.runInContext('globallang = language === "ru" ? "en" : "ru"; trackGenerations = true;', sandbox);
        sandbox.renderCurrentGeneration(jobState('running', { attempts: 1 }));
        sandbox.renderCurrentGeneration(jobState('failed', { attempts: 1, error_code: 'artifact_too_large' }));
        sandbox.setLanguage(language, false);
        const element = id => sandbox.document.getElementById(id);
        assert.equal(element('error-message').textContent, message);
        assert.equal(element('error-message').style.display, 'block');
        assert.equal(element('progress-container').style.display, 'none');
        assert.equal(element('download-button').style.display, 'none');
        assert.equal(element('generate-button').disabled, false);
        assert.equal(element('search-input').disabled, false);
    }
});

const genericFailure = { attempts: 3 };
const sizeFailure = { attempts: 1, error_code: 'artifact_too_large' };
const genericMessage = 'Generation failed.';
const sizeMessage = 'The model exceeds the 64 MiB limit. Try describing a simpler shape.';

for (const [transition, first, firstMessage, second, secondMessage] of [
    ['worker_failed → artifact_too_large', genericFailure, genericMessage, sizeFailure, sizeMessage],
    ['artifact_too_large → worker_failed', sizeFailure, sizeMessage, genericFailure, genericMessage],
]) {
    test(`updates the failure message after a missed manual retry: ${transition}`, () => {
        const sandbox = client();
        const error = sandbox.document.getElementById('error-message');
        sandbox.renderCurrentGeneration(jobState('failed', first));
        assert.equal(error.textContent, firstMessage);
        sandbox.renderCurrentGeneration(jobState('failed', second));
        assert.equal(error.textContent, secondMessage);
        assert.equal(error.style.display, 'block');
    });
}

test('download notices time out only while current and leave errors visible', () => {
    const callbacks = [];
    const cleared = [];
    const sandbox = client({
        setTimeout(callback, ms) { callbacks.push({ callback, ms }); return callbacks.length; },
        clearTimeout(id) { cleared.push(id); },
    });
    const status = sandbox.document.getElementById('format-download-status');
    sandbox.downloadStatus('Download started.', true);
    sandbox.downloadStatus('Next download started.', true);
    assert.deepEqual(callbacks.map(({ ms }) => ms), [4000, 4000]);
    assert.ok(cleared.includes(1));
    callbacks[0].callback();
    assert.equal(status.textContent, 'Next download started.');
    callbacks[1].callback();
    assert.equal(status.textContent, '');
    sandbox.downloadStatus('Download started.', true);
    sandbox.downloadStatus('Conversion failed.');
    callbacks[2].callback();
    assert.equal(status.textContent, 'Conversion failed.');
    assert.equal(callbacks.length, 3);
});

test('a lost submission response retries with the same key and recovers the active job', async () => {
    const keys = [];
    let reconciled;
    const restored = new Promise(resolve => { reconciled = resolve; });
    const sandbox = client({
        async structoPost(url, options) {
            assert.equal(url, '/generate_model');
            keys.push(options.idempotencyKey);
            if (keys.length === 1) throw new Error('Lost response');
            return response(202, { job_id: jobId, status: 'queued' });
        },
        async fetch(url) {
            assert.equal(url, '/generation_current');
            reconciled();
            return response(200, jobState('queued'));
        },
    });
    vm.runInContext('trackGenerations = true; generationStateKnown = true;', sandbox);
    await sandbox.generateModel('Synthetic prompt');
    await restored;
    assert.equal(keys.length, 2);
    assert.match(keys[0], /^[a-f0-9-]{36}$/);
    assert.equal(keys[0], keys[1]);
    assert.equal(sandbox.document.getElementById('generate-button').disabled, true);
    assert.equal(sandbox.document.getElementById('progress-text').textContent, 'Waiting in queue…');
});

test('uses the displayed model and downloads the selected conversion response', async () => {
    const formats = [{ id: 'stl', extension: '.stl' }, { id: 'obj', extension: '.obj' }];
    const downloads = [];
    const fetches = {
        async fetch(url) {
            assert.equal(url, '/api/formats');
            return response(200, { formats });
        },
        async structoPost(url, options) {
            assert.match(url, /^\/api\/convert\/(selected|other)\.obj$/);
            assert.equal(JSON.parse(options.body).format, 'stl');
            const filename = url.split('/').pop().replace('.obj', '_stl.stl');
            return response(200, {
                success: true, filename, url: `/download_converted/${filename}`,
            });
        },
    };
    const first = client(fetches);
    const second = client({ ...fetches, localStorage: first.localStorage });
    const prepareTab = (tab, model) => {
        tab.document.createElement = () => ({
            click() { downloads.push([this.href, this.download]); },
        });
        tab.document.body = { appendChild() {}, removeChild() {} };
        const modelUrl = `/models/${model}`;
        tab.localStorage.setItem('lastModelUrl', modelUrl);
        vm.runInContext(`loadedModelUrl = ${JSON.stringify(modelUrl)};`, tab);
        tab.showFormatSelectModal = (filename, choices) => {
            assert.equal(filename, model);
            assert.deepEqual(choices, formats);
            tab.confirm = () => tab.convertAndDownload(filename, choices[0].id);
        };
    };
    prepareTab(first, 'selected.obj');
    await first.downloadModel();
    prepareTab(second, 'other.obj');
    await second.downloadModel();
    vm.runInContext('loadedModelUrl = "/models/later.obj"; modelLoadSequence++;', first);
    await second.confirm();
    await first.confirm();
    assert.deepEqual(downloads, [
        ['/download_converted/other_stl.stl', 'other_stl.stl'],
        ['/download_converted/selected_stl.stl', 'selected_stl.stl'],
    ]);
});

test('restores only the server result and falls back to downloading that exact OBJ', async () => {
    const reloaded = client({ fetch: async path => path === '/generation_current'
        ? response(200, jobState('succeeded', { model_url: '/models/_first.obj' })) : response(503) });
    reloaded.sessionStorage.setItem('lastModelUrl', '/models/obsolete.obj');
    reloaded.localStorage.setItem('lastModelUrl', '/models/other-account.obj');
    reloaded.loadModelWithRetry = url => {
        assert.equal(url, '/models/_first.obj');
        vm.runInContext('loadedModelUrl = "/models/_first.obj";', reloaded);
    };
    vm.runInContext('trackGenerations = true;', reloaded);
    await reloaded.refreshGeneration();
    assert.equal(reloaded.document.getElementById('model-load-status').textContent, '');
    await reloaded.downloadModel();
    assert.equal(reloaded.window.location.href, '/download_model/_first.obj');
});

test('rejects conversion URLs outside the exact route for the requested model and format', async () => {
    for (const url of ['//example.invalid/file.stl', '/download_converted/other_stl.stl',
        '/download_converted/selected_stl.stl?file=other']) {
        const sandbox = client({
            async structoPost() {
                return response(200, { success: true, filename: 'selected_stl.stl', url });
            },
        });
        let clicked = false;
        sandbox.document.createElement = () => ({ click() { clicked = true; } });
        sandbox.document.body = { appendChild() {}, removeChild() {} };
        await sandbox.convertAndDownload('selected.obj', 'stl');
        assert.equal(clicked, false);
        assert.match(sandbox.document.getElementById('format-download-status').textContent, /Не удалось/);
    }
});

const THREE = require('../static/vendor/three.min.js');

const loaderSource = fs.readFileSync(path.join(__dirname, '../static/js/GeneratedOBJLoader.js'), 'utf8');
const Loader = vm.runInNewContext(loaderSource + '\nGeneratedOBJLoader', { THREE, TextDecoder });

test('frames only vertices referenced by generated faces', async () => {
    const obj = [
        'v 1000000000 0 0',
        'v 0 0 0',
        'v 4 0 0',
        'v 0 3 0',
        'v 0 -1000000000 0',
        'f 2 3 4',
    ].join('\n');
    const body = new ReadableStream({
        start(controller) {
            controller.enqueue(new TextEncoder().encode(obj));
            controller.close();
        },
    });

    const object = await new Loader().parse(body);
    const box = new THREE.Box3().setFromObject(object);
    assert.deepEqual(box.min.toArray(), [0, 0, 0]);
    assert.deepEqual(box.max.toArray(), [4, 3, 0]);
    assert.deepEqual(box.getCenter(new THREE.Vector3()).toArray(), [2, 1.5, 0]);
    const { geometry } = object.children[0];
    assert.deepEqual(Array.from(geometry.index.array), [1, 2, 3]);
    assert.equal(geometry.boundingSphere.radius, 2.5);
});

test('streams a large colored mesh into indexed Three.js geometry', async () => {
    const side = 640;
    const encoder = new TextEncoder();
    let size = 0;
    let vertex = 0;
    let row = 0;
    let pending = new Uint8Array();
    const body = new ReadableStream({
        pull(controller) {
            if (pending.length) {
                controller.enqueue(pending);
                pending = new Uint8Array();
                return;
            }
            let records = '';
            if (vertex < side ** 2) {
                for (let stop = Math.min(vertex + side, side ** 2); vertex < stop; vertex++) {
                    const x = (vertex % side / side).toFixed(10);
                    const y = (Math.floor(vertex / side) / side).toFixed(10);
                    records += `v ${x} ${y} 0.0000000000 0.125000 0.375000 0.750000\n`;
                }
            } else if (row < side - 1) {
                for (let col = 0; col < side - 1; col++) {
                    const a = row * side + col + 1;
                    const b = a + side;
                    records += `f ${a} ${a + 1} ${b}\nf ${a + 1} ${b + 1} ${b}\n`;
                }
                row++;
            } else {
                controller.close();
                return;
            }
            const bytes = encoder.encode(records);
            size += bytes.byteLength;
            pending = bytes.subarray(-7);
            controller.enqueue(bytes.subarray(0, -7));
        },
    });

    const object = await new Loader().parse(body);
    assert.ok(size > 32 * 1024 * 1024 && size <= 64 * 1024 * 1024);
    const { geometry, material } = object.children[0];
    assert.equal(geometry.getAttribute('position').count, side ** 2);
    assert.equal(geometry.getAttribute('color').getX(0), 0.125);
    assert.equal(geometry.index.count, 6 * (side - 1) ** 2);
    assert.equal(geometry.index.getX(2), side);
    assert.equal(material.vertexColors, true);
    assert.equal(material.flatShading, true);
    assert.ok(new THREE.Box3().setFromObject(object).max.x > 0.99);
});
