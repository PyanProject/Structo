function structoPost(path, { body } = {}) {
    const url = new URL(path, window.location.origin);
    if (url.origin !== window.location.origin) {
        return Promise.reject(new Error('Invalid request origin'));
    }
    const token = document.cookie.split('; ').find(cookie => cookie.startsWith('structo_csrf='));
    return fetch(url.href, {
        method: 'POST',
        credentials: 'same-origin',
        redirect: 'error',
        headers: {
            'Content-Type': 'application/json',
            'X-CSRF-Token': token ? token.slice('structo_csrf='.length) : '',
        },
        body,
    });
}

document.addEventListener('DOMContentLoaded', () => {
    const actions = new Map([
        ['generate', () => goToGeneration()],
        ['language-ru', () => setLanguage('ru')],
        ['language-en', () => setLanguage('en')],
        ['account-language-ru', () => changeAccountLanguage('ru')],
        ['account-language-en', () => changeAccountLanguage('en')],
        ['subscription-language-ru', () => setSubsLanguage('ru')],
        ['subscription-language-en', () => setSubsLanguage('en')],
        ['open-login', () => openModal()],
        ['close-login', () => closeModal()],
        ['submit-login', () => submitLogin()],
        ['show-login', () => switchToLogin()],
        ['show-register', () => switchToRegister()],
        ['submit-register', () => submitRegister()],
        ['subscriptions', () => handleSubscriptionsClick()],
        ['download', () => downloadModel()],
        ['reset-camera', () => resetCamera()],
        ['close-recovery', () => closeRecoveryModal()],
        ['submit-recovery', () => submitPasswordRecovery()],
        ['close-format', () => closeFormatSelectModal()],
    ]);
    for (const button of document.querySelectorAll('button[data-action]')) {
        button.onclick = actions.get(button.dataset.action);
    }
});
