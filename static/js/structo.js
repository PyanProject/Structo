function structoPost(path, { body, idempotencyKey, signal } = {}) {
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
            ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}),
        },
        body,
        signal,
    });
}

document.addEventListener('DOMContentLoaded', () => {
    const accountButton = document.querySelector('#account-link[aria-controls="user-menu"]');
    const accountMenu = document.getElementById('user-menu');
    if (accountButton && accountMenu) {
        const setOpen = open => {
            accountMenu.hidden = !open;
            accountButton.setAttribute('aria-expanded', String(open));
        };
        accountButton.addEventListener('click', () => setOpen(accountMenu.hidden));
        document.addEventListener('click', event => {
            if (!accountButton.contains(event.target) && !accountMenu.contains(event.target)) setOpen(false);
        });
        document.addEventListener('keydown', event => {
            if (event.key === 'Escape' && !accountMenu.hidden) {
                setOpen(false);
                accountButton.focus();
            }
        });
        document.getElementById('logout-button').addEventListener('click', async () => {
            const response = await structoPost('/logout').catch(() => null);
            if (response?.ok) window.location.reload();
        });
    }

    const login = document.getElementById('protected-login');
    if (login) login.addEventListener('submit', async event => {
        event.preventDefault();
        const button = document.getElementById('login-button');
        const status = document.getElementById('login-status');
        const english = document.documentElement.lang === 'en';
        button.disabled = true;
        try {
            const response = await structoPost('/auth', {
                body: JSON.stringify({
                    action: 'login',
                    username: document.getElementById('login-username').value,
                    password: document.getElementById('login-password').value,
                    remember_me: document.getElementById('remember-me').checked,
                    next: login.dataset.next,
                }),
            });
            if (response.ok) {
                const data = await response.json();
                window.location.assign(data.next);
                return;
            }
            status.textContent = response.status === 401
                ? (english ? 'Incorrect username or password.' : 'Неверный логин или пароль.')
                : (english ? 'Sign-in unavailable. Try again shortly.' : 'Вход недоступен. Повторите попытку позже.');
        } catch {
            status.textContent = english ? 'Sign-in unavailable.' : 'Вход недоступен.';
        } finally {
            button.disabled = false;
        }
    });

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
