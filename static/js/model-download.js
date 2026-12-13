let downloadNoticeTimer;
let downloadNoticeVersion = 0;

function downloadStatus(message, temporary = false) {
    clearTimeout(downloadNoticeTimer);
    const version = ++downloadNoticeVersion;
    const status = document.getElementById('format-download-status');
    if (status) {
        status.textContent = message;
        if (temporary) {
            downloadNoticeTimer = setTimeout(() => {
                if (version === downloadNoticeVersion) status.textContent = '';
            }, 4000);
        }
    }
    return version;
}

async function chooseModelFormat(filename, prompt, isCurrent = () => true) {
    downloadStatus('');
    let formats;
    try {
        const response = await fetch('/api/formats', { signal: AbortSignal.timeout(5000) });
        if (!response.ok) throw new Error();
        ({ formats } = await response.json());
        if (!Array.isArray(formats) || !formats.length || !formats.every(format =>
            /^[a-z0-9]+$/.test(format?.id) && format.extension === `.${format.id}`
        )) throw new Error();
    } catch {
        if (isCurrent()) window.location.href = `/download_model/${filename}`;
        return;
    }
    if (isCurrent()) showFormatSelectModal(filename, formats, prompt);
}

function showFormatSelectModal(filename, formats, prompt) {
    const dialog = document.getElementById('format-select-modal');
    if (dialog.open) return;
    const form = document.getElementById('format-select-form');
    const container = document.getElementById('formats-container');
    const preferred = formats.find(format => format.id === 'obj') || formats[0];
    container.replaceChildren(...formats.map(format => {
        const label = document.createElement('label');
        label.className = 'format-choice';
        const radio = document.createElement('input');
        radio.type = 'radio';
        radio.name = 'format';
        radio.value = format.id;
        radio.checked = format === preferred;
        const title = document.createElement('span');
        title.textContent = `${format.extension} — ${format.name || format.id.toUpperCase()}`;
        label.append(radio, title);
        return label;
    }));
    form.onsubmit = event => {
        event.preventDefault();
        const selected = container.querySelector('input:checked');
        if (selected) {
            closeFormatSelectModal();
            if (selected.value === 'obj') window.location.href = `/download_model/${filename}`;
            else convertAndDownload(filename, selected.value, prompt);
        }
    };
    dialog.showModal();
    container.querySelector('input:checked')?.focus();
}

function closeFormatSelectModal() {
    document.getElementById('format-select-modal')?.close();
}

async function convertAndDownload(filename, format, prompt = '') {
    const english = document.documentElement?.lang === 'en';
    const version = downloadStatus(english ? 'Converting model…' : 'Конвертация модели…');
    try {
        const response = await structoPost(`/api/convert/${filename}`, {
            body: JSON.stringify({ format, prompt: prompt || 'Без описания' }),
        });
        const data = await response.json();
        const expected = `${filename.slice(0, -4)}_${format}.${format}`;
        const url = `/download_converted/${expected}`;
        if (!response.ok || data.success !== true || data.filename !== expected || data.url !== url) {
            throw new Error('Invalid conversion response');
        }
        const link = document.createElement('a');
        link.href = data.url;
        link.download = data.filename;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        if (version === downloadNoticeVersion) downloadStatus(english ? 'Download started.' : 'Скачивание началось.', true);
    } catch {
        if (version === downloadNoticeVersion) {
            downloadStatus(english ? 'Could not download the converted model.' : 'Не удалось скачать конвертированную модель.');
        }
    }
}
