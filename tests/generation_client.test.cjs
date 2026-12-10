const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = ['../static/js/model-download.js', '../static/scripts.js']
    .map(file => fs.readFileSync(path.join(__dirname, file), 'utf8')).join('\n');
const jobId = 'c0ffee00-1000-4000-8000-000000000001';
const statusPath = '/generation_progress/' + jobId;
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
        clearTimeout() {}, ...overrides,
    });
    vm.runInContext(source + '\ngloballang = "en";', sandbox);
    return sandbox;
}

test('bounds outage retries and keeps the previous job available after reload and a new submission', async () => {
    const delays = [];
    const secondJob = 'c0ffee00-1000-4000-8000-000000000002';
    let submissions = 0;
    let checks = 0;
    let recovering = false;
    const sandbox = client({
        setTimeout(callback, ms) { delays.push(ms); queueMicrotask(callback); },
        async structoPost(url) {
            assert.equal(url, '/generate_model');
            submissions++;
            const id = submissions === 1 ? jobId : secondJob;
            return response(202, { job_id: id, status_url: '/generation_progress/' + id });
        },
        async fetch(url, { signal }) {
            assert.ok(signal instanceof AbortSignal);
            if (url === '/generation_progress/' + secondJob) {
                return response(200, { job_id: secondJob, status: 'failed' });
            }
            assert.equal(url, statusPath);
            checks++;
            if (!recovering) {
                if (checks === 1) throw new Error('simulated network error');
                return response(503);
            }
            return response(200, { job_id: jobId, status: checks === 6 ? 'running' : 'failed' });
        },
    });
    await sandbox.generateModel('synthetic cube');
    assert.equal(checks, 5);
    assert.deepEqual(delays, [1000, 2000, 4000, 8000]);
    assert.equal(sandbox.sessionStorage.getItem('savedGenerationIds'), jobId);
    assert.match(sandbox.document.getElementById('error-message').textContent, /resume tracking/);
    assert.equal(sandbox.document.getElementById('generate-button').disabled, false);
    const reloaded = client({ sessionStorage: sandbox.sessionStorage });
    reloaded.checkForPreviousGeneration();
    assert.equal(reloaded.document.getElementById('saved-generation-job').options[0].value, jobId);
    assert.equal(reloaded.document.getElementById('resume-generation').href, '/generate?job=' + jobId);
    await sandbox.generateModel('synthetic next model');
    assert.equal(submissions, 2);
    assert.equal(sandbox.sessionStorage.getItem('savedGenerationIds'), jobId);
    recovering = true;
    await sandbox.generateModel('', jobId);
    assert.equal(checks, 7);
    assert.equal(submissions, 2);
    assert.equal(sandbox.sessionStorage.getItem('savedGenerationIds'), '');
    assert.equal(sandbox.document.getElementById('generate-button').disabled, false);
});

test('a brief transport failure recovers and pause only aborts the local status request', async () => {
    let checks = 0;
    let statusRequestStarted;
    const requested = new Promise(resolve => { statusRequestStarted = resolve; });
    const sandbox = client({
        setTimeout(callback) { queueMicrotask(callback); },
        async structoPost(url) {
            assert.equal(url, '/generate_model');
            return response(202, { job_id: jobId, status_url: statusPath });
        },
        async fetch(url, { signal }) {
            assert.equal(url, statusPath);
            checks++;
            if (checks === 1) throw new Error('brief outage');
            if (checks === 2) return response(200, { job_id: jobId, status: 'running' });
            statusRequestStarted();
            return new Promise((resolve, reject) => {
                signal.addEventListener('abort', () => reject(signal.reason), { once: true });
            });
        },
    });
    const tracking = sandbox.generateModel('synthetic mesh');
    await requested;
    assert.equal(sandbox.document.getElementById('progress-text').textContent, 'Generating model…');
    sandbox.document.getElementById('pause-generation').onclick();
    await tracking;
    assert.equal(checks, 3);
    assert.match(sandbox.document.getElementById('error-message').textContent, /Tracking paused/);
    assert.equal(sandbox.sessionStorage.getItem('savedGenerationIds'), jobId);
    assert.equal(sandbox.document.getElementById('generate-button').disabled, false);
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

test('restores the tab model before shared storage and falls back to its original OBJ', async () => {
    const first = client({ fetch: async () => response(503) });
    const second = client({ localStorage: first.localStorage });
    first.sessionStorage.setItem('lastModelUrl', '/models/_first.obj');
    second.localStorage.setItem('lastModelUrl', '/models/second.obj');
    const reloaded = client({
        sessionStorage: first.sessionStorage,
        localStorage: first.localStorage,
        fetch: async () => response(503),
    });
    reloaded.loadModelWithRetry = url => assert.equal(url, '/models/_first.obj');
    reloaded.checkForPreviousGeneration();
    vm.runInContext('loadedModelUrl = "/models/_first.obj";', reloaded);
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
