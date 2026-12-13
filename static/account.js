// Функции для страницы личного кабинета
// Словарь переводов для личного кабинета
const accountTranslations = {
    ru: {
        accountTitle: "Личный кабинет",
        loading: "Загрузка...",
        myModels: "Мои модели",
        settings: "Настройки",
        noModels: "У вас пока нет сгенерированных моделей",
        createFirst: "Создайте свою первую модель в генераторе",
        createModel: "Создать модель",
        view: "Просмотр",
        download: "Скачать",
        unknownDate: "Неизвестная дата",
        changePassword: "Изменить пароль",
        currentPassword: "Текущий пароль",
        newPassword: "Новый пароль",
        confirmPassword: "Подтвердите пароль",
        passwordChanged: "Пароль успешно изменен",
        passwordError: "Ошибка при изменении пароля",
        fillAllFields: "Пожалуйста, заполните все поля",
        passwordsDontMatch: "Новые пароли не совпадают",
        tryLater: "Произошла ошибка, попробуйте позже",
        saveSettings: "Сохранить настройки",
        settingsSaved: "Настройки успешно сохранены",
        settingsError: "Ошибка при сохранении настроек",
        displayName: "Отображаемое имя",
        yourName: "Ваше имя",
        accountSettings: "Настройки аккаунта",
        dangerZone: "Опасная зона",
        warningText: "Эти действия нельзя отменить. Будьте осторожны!",
        logout: "Выйти из аккаунта",
        modelsTab: "Мои модели",
        settingsTab: "Настройки",
        genLink: "Генератор",
        ForgotPassword: "Забыли пароль?"
    },
    en: {
        accountTitle: "My Account",
        loading: "Loading...",
        myModels: "My Models",
        settings: "Settings",
        noModels: "You have no generated models yet",
        createFirst: "Create your first model in the generator",
        createModel: "Create Model",
        view: "View",
        download: "Download",
        unknownDate: "Unknown date",
        changePassword: "Change Password",
        currentPassword: "Current Password",
        newPassword: "New Password",
        confirmPassword: "Confirm Password",
        passwordChanged: "Password changed successfully",
        passwordError: "Error changing password",
        fillAllFields: "Please fill in all fields",
        passwordsDontMatch: "New passwords do not match",
        tryLater: "An error occurred, please try later",
        saveSettings: "Save Settings",
        settingsSaved: "Settings saved successfully",
        settingsError: "Error saving settings",
        displayName: "Display Name",
        yourName: "Your name",
        accountSettings: "Account Settings",
        dangerZone: "Danger Zone",
        warningText: "These actions cannot be undone. Be careful!",
        logout: "Logout",
        modelsTab: "My Models",
        settingsTab: "Settings",
        genLink: "Generator",
        ForgotPassword: "Forgot password?"
    }
};

// Функция для установки языка на странице личного кабинета
function setAccountLanguage(lang) {
    accountLang = lang;
    document.documentElement.lang = lang;
    const t = accountTranslations[lang] || accountTranslations.ru;
    // Заголовок
    const title = document.querySelector('.account-title');
    if (title) title.textContent = t.accountTitle;
    // Имя пользователя и email (если еще не загружены)
    const username = document.getElementById('profile-username');
    if (username && (!username.textContent || username.textContent === 'Загрузка...' || username.textContent === 'Loading...')) username.textContent = t.loading;
    const email = document.getElementById('profile-email');
    if (email && (!email.textContent || email.textContent === 'Загрузка...' || email.textContent === 'Loading...')) email.textContent = t.loading;
    // Вкладки
    document.querySelector('[data-tab="models"]').textContent = t.modelsTab;
    document.querySelector('[data-tab="settings"]').textContent = t.settingsTab;
    document.querySelector('#account-support-tab').textContent = lang === 'en' ? 'Support' : 'Поддержка';
    // Пустой блок моделей
    const modelsEmpty = document.getElementById('models-empty');
    if (modelsEmpty) {
        const h3 = modelsEmpty.querySelector('h3');
        if (h3) h3.textContent = t.noModels;
        const p = modelsEmpty.querySelector('p');
        if (p) p.textContent = t.createFirst;
        const btn = modelsEmpty.querySelector('a.btn-primary');
        if (btn) btn.textContent = t.createModel;
    }
    // Настройки
    const settingsTab = document.getElementById('settings-tab');
    if (settingsTab) {
        const sectionTitles = settingsTab.querySelectorAll('.section-title');
        if (sectionTitles.length > 0) sectionTitles[0].textContent = t.changePassword;
        if (sectionTitles.length > 1) sectionTitles[1].textContent = t.accountSettings;
        if (sectionTitles.length > 2) sectionTitles[2].textContent = t.dangerZone;
        // Лейблы и плейсхолдеры
        const labels = settingsTab.querySelectorAll('label');
        if (labels.length > 0) labels[0].textContent = t.currentPassword;
        if (labels.length > 1) labels[1].textContent = t.newPassword;
        if (labels.length > 2) labels[2].textContent = t.confirmPassword;
        if (labels.length > 3) labels[3].textContent = t.displayName;
        const displayNameInput = document.getElementById('display-name');
        if (displayNameInput) displayNameInput.placeholder = t.yourName;
        // Кнопки
        const changePassBtn = document.getElementById('change-password-btn');
        if (changePassBtn) changePassBtn.textContent = t.changePassword;
        const saveSettingsBtn = document.getElementById('save-settings-btn');
        if (saveSettingsBtn) saveSettingsBtn.textContent = t.saveSettings;
        const logoutBtn = document.getElementById('logout-btn');
        if (logoutBtn) logoutBtn.textContent = t.logout;
        // Опасная зона
        const warningText = settingsTab.querySelector('.warning-text');
        if (warningText) warningText.textContent = t.warningText;

        const genBtn = document.getElementById('gen-link');
        genBtn.textContent = t.genLink;
        const frgtPass = document.getElementById('forgot-password-btn');
        frgtPass.textContent = t.ForgotPassword;
        
    }
}

// Для этого определяем глобальную переменную accountLang
let accountLang = document.documentElement.lang || 'ru';

// Функция для смены языка (например, по кнопке)
function changeAccountLanguage(lang) {
    setAccountLanguage(lang);
    saveCurrentLanguage(lang);
}

// Вызвать setAccountLanguage при загрузке
setAccountLanguage(accountLang);

getCurrentLanguage();

// Ждем загрузку DOM
document.addEventListener('DOMContentLoaded', function() {
    // Скрываем лоадер после загрузки страницы
    const loaderOverlay = document.getElementById('loader-overlay');
    if (loaderOverlay) {
        setTimeout(() => {
            loaderOverlay.style.display = 'none';
        }, 500);
    }

    // Проверка авторизации
    checkAuthStatus();

    // Инициализация вкладок
    initTabs();

    // Загружаем данные пользователя
    loadUserProfile();

    // Загружаем модели пользователя
    loadUserModels();

    // Добавляем обработчики событий для форм
    addFormEventListeners();


});

// Проверка статуса авторизации
function checkAuthStatus() {
    fetch('/auth_status')
        .then(response => response.json())
        .then(data => {
            if (!data.authenticated) {
                // Если пользователь не авторизован, перенаправляем на главную страницу
                window.location.href = '/login?next=%2Faccount';
            }
        })
        .catch(error => {
            console.error('Ошибка при проверке авторизации:', error);
        });
}

// Функция для отправки запроса на восстановление пароля
function submitPasswordRecovery() {
    const message = document.getElementById('error-message-modal-recovery');
    message.style.display = 'block';
    message.textContent = accountLang === 'ru'
        ? 'Восстановление по email отключено в локальной версии.'
        : 'Email recovery is disabled in this local prototype.';
}

// Обновляем обработчик для ссылки "Забыли пароль?"
document.addEventListener('DOMContentLoaded', function() {
    const forgotLink = document.getElementById('forgot-password-btn');
    if (forgotLink) {
        forgotLink.onclick = function(e) {
            e.preventDefault();
            openRecoveryModal();
        };
    }
});

function closeRecoveryModal() {
    const modal = document.getElementById('password-recovery-modal');
    document.getElementById('correct-message-modal-recovery').style.display = 'none';
    modal.classList.remove('active');
    setTimeout(() => {
        modal.style.display = 'none';
    }, 300);
}

// Функция для открытия модального окна восстановления пароля
function openRecoveryModal() {
    const modal = document.getElementById('password-recovery-modal');
    modal.style.display = 'flex';
    setTimeout(() => {
        modal.classList.add('active');
    }, 10);

    if (accountLang == "ru") {
        document.getElementById('rec-title').textContent = "Восстановление пароля";
        document.getElementById('rec-msg').textContent = "Введите ваш никнейм для восстановления пароля";
        document.getElementById('recovery-username').placeholder = "Никнейм";
        document.getElementById('rec-btn').textContent = "Восстановить пароль";
    }   else {
        document.getElementById('rec-title').textContent = "Password recovery";
        document.getElementById('rec-msg').textContent = "Enter your nickname to recover your password";
        document.getElementById('recovery-username').placeholder = "Nickname";
        document.getElementById('rec-btn').textContent = "Recover password";
    }
    
    // Закрываем окно авторизации
    //document.getElementById('modal-overlay').style.display = 'none';
}

// Инициализация вкладок
function initTabs() {
    const tabButtons = document.querySelectorAll('button[data-tab]');
    const tabPanes = document.querySelectorAll('.tab-pane');

    tabButtons.forEach(button => {
        button.addEventListener('click', function() {
            // Убираем активные классы у всех кнопок и панелей
            tabButtons.forEach(btn => {
                btn.classList.remove('active');
                btn.removeAttribute('aria-current');
            });
            tabPanes.forEach(pane => pane.classList.remove('active'));

            // Добавляем активный класс к нажатой кнопке
            this.classList.add('active');
            this.setAttribute('aria-current', 'location');

            // Отображаем соответствующую панель
            const tabId = this.getAttribute('data-tab');
            document.getElementById(`${tabId}-tab`).classList.add('active');
        });
    });
    if (location.hash === '#settings-tab') document.querySelector('[data-tab="settings"]').click();
}

// Загрузка профиля пользователя
function loadUserProfile() {
    fetch('/user_profile')
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                document.getElementById('profile-username').textContent = data.display_name || data.username;
                document.getElementById('profile-email').textContent = data.email;
                
                // Если есть отображаемое имя, заполняем его в форму настроек
                if (data.display_name) {
                    document.getElementById('display-name').value = data.display_name;
                }
            } else {
                console.error('Ошибка при загрузке профиля:', data.message);
            }
        })
        .catch(error => {
            console.error('Ошибка при загрузке профиля:', error);
        });
}

// Keep one active preview so a long history does not allocate multiple WebGL contexts.
let closeActivePreview;

async function loadUserModels() {
    const status = document.getElementById('models-status');
    const t = accountTranslations[accountLang] || accountTranslations.ru;
    status.textContent = t.loading;
    try {
        const response = await fetch('/user_models');
        if (response.status === 401) {
            window.location.assign('/login?next=%2Faccount');
            return;
        }
        if (!response.ok) throw new Error();
        const { models } = await response.json();
        document.getElementById('models-empty').style.display = models.length ? 'none' : 'block';
        renderModelGrid(models);
        status.textContent = '';
    } catch {
        status.textContent = t.tryLater;
    }
}

function renderModelGrid(models) {
    closeActivePreview?.();
    const grid = document.getElementById('models-grid');
    const english = accountLang === 'en';
    grid.replaceChildren();
    for (const model of models) {
        const card = document.createElement('article');
        card.className = 'model-card';
        card.innerHTML = `
            <div class="model-thumbnail" hidden></div>
            <div class="model-info">
                <h3 class="model-name"></h3>
                <time class="model-date"></time>
                <p class="preview-status" role="status"></p>
                <div class="model-actions"></div>
            </div>
        `;
        card.querySelector('.model-name').textContent = model.prompt || model.filename;
        const time = card.querySelector('time');
        time.dateTime = model.created_at;
        time.textContent = new Date(model.created_at).toLocaleString(english ? 'en' : 'ru-RU');
        const actions = card.querySelector('.model-actions');
        const status = card.querySelector('.preview-status');
        const addLink = (label, href) => {
            const link = document.createElement('a');
            link.className = 'user-action';
            link.textContent = label;
            link.href = href;
            actions.append(link);
        };

        if (model.model_url) {
            const preview = document.createElement('button');
            preview.type = 'button';
            preview.className = 'user-action';
            preview.textContent = english ? 'Preview' : 'Предпросмотр';
            preview.setAttribute('aria-expanded', 'false');
            preview.addEventListener('click', () => toggleModelPreview(card, model, preview));
            const formats = document.createElement('button');
            formats.type = 'button';
            formats.className = 'user-action';
            formats.textContent = english ? 'Formats' : 'Форматы';
            formats.addEventListener('click', () => chooseModelFormat(model.filename, model.prompt));
            actions.append(preview);
            addLink(english ? 'Full view' : 'Полный просмотр', model.view_url);
            addLink(english ? 'Download OBJ' : 'Скачать OBJ', model.download_url);
            actions.append(formats);
        } else if (model.converted) {
            status.textContent = english ? 'Conversion without an identified source' : 'Конвертация без установленного исходника';
            addLink((english ? 'Download ' : 'Скачать ') + model.filename.split('.').pop().toUpperCase(), model.download_url);
        } else {
            status.textContent = english ? 'Source OBJ unavailable' : 'Исходный OBJ недоступен';
        }
        for (const format of model.formats) {
            addLink((english ? 'Download ' : 'Скачать ') + format.extension, format.download_url);
        }
        grid.append(card);
    }
}

async function toggleModelPreview(card, model, button) {
    const container = card.querySelector('.model-thumbnail');
    if (!container.hidden) {
        closeActivePreview?.();
        return;
    }
    closeActivePreview?.();

    const controller = new AbortController();
    const english = accountLang === 'en';
    const status = card.querySelector('.preview-status');
    let viewer;
    closeActivePreview = () => {
        controller.abort();
        viewer?.dispose();
        container.hidden = true;
        button.setAttribute('aria-expanded', 'false');
        status.textContent = '';
        closeActivePreview = null;
    };
    container.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    status.textContent = english ? 'Loading preview…' : 'Загрузка предпросмотра…';
    try {
        const object = await fetchModelObject(model.model_url, controller.signal);
        if (controller.signal.aborted) {
            disposeModel(object);
            return;
        }
        if (object) {
            try {
                viewer = createModelViewer(container);
                viewer.show(object);
            } catch (error) {
                disposeModel(object);
                throw error;
            }
        }
        status.textContent = object ? '' : (english ? 'Source OBJ unavailable' : 'Исходный OBJ недоступен');
    } catch {
        if (!controller.signal.aborted) {
            status.textContent = english ? 'Could not load preview.' : 'Не удалось загрузить предпросмотр.';
        }
    }
}

// Добавление обработчиков событий для форм
function addFormEventListeners() {
    // Изменение пароля
    const changePasswordForm = document.getElementById('change-password-btn');
    if (changePasswordForm) {
        changePasswordForm.addEventListener('click', function() {
            const currentPassword = document.getElementById('current-password').value;
            const newPassword = document.getElementById('new-password').value;
            const confirmPassword = document.getElementById('confirm-password').value;
            const messageElement = document.getElementById('password-change-message');
            const t = accountTranslations[accountLang] || accountTranslations.ru;

            // Валидация
            if (!currentPassword || !newPassword || !confirmPassword) {
                messageElement.textContent = t.fillAllFields;
                messageElement.className = 'form-message error';
                return;
            }

            if (newPassword !== confirmPassword) {
                messageElement.textContent = t.passwordsDontMatch;
                messageElement.className = 'form-message error';
                return;
            }

            // Отправка запроса на изменение пароля
            structoPost('/change_password', {
                body: JSON.stringify({
                    current_password: currentPassword,
                    new_password: newPassword
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    messageElement.textContent = t.passwordChanged;
                    messageElement.className = 'form-message success';
                    // Очищаем поля
                    document.getElementById('current-password').value = '';
                    document.getElementById('new-password').value = '';
                    document.getElementById('confirm-password').value = '';
                } else {
                    messageElement.textContent = data.message || t.passwordError;
                    messageElement.className = 'form-message error';
                }
            })
            .catch(error => {
                console.error('Ошибка при изменении пароля:', error);
                messageElement.textContent = t.tryLater;
                messageElement.className = 'form-message error';
            });
        });
    }

    // Сохранение настроек аккаунта
    const saveSettingsBtn = document.getElementById('save-settings-btn');
    if (saveSettingsBtn) {
        saveSettingsBtn.addEventListener('click', function() {
            const displayName = document.getElementById('display-name').value;
            const messageElement = document.getElementById('settings-message');
            const t = accountTranslations[accountLang] || accountTranslations.ru;

            structoPost('/update_profile', {
                body: JSON.stringify({
                    display_name: displayName
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    messageElement.textContent = t.settingsSaved;
                    messageElement.className = 'form-message success';
                    window.location.reload();
                } else {
                    messageElement.textContent = data.message || t.settingsError;
                    messageElement.className = 'form-message error';
                }
            })
            .catch(error => {
                console.error('Ошибка при сохранении настроек:', error);
                messageElement.textContent = t.tryLater;
                messageElement.className = 'form-message error';
            });
        });
    }

    // Выход из аккаунта
    const logoutBtn = document.getElementById('logout-btn');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', function() {
            structoPost('/logout')
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        window.location.href = '/';
                    }
                })
                .catch(error => {
                    console.error('Ошибка при выходе из аккаунта:', error);
                });
        });
    }
} 

async function getCurrentLanguage() {
    const response = await fetch('/set_language', {
        method: 'GET',
        headers: {
            'Content-Type': 'application/json',
        }
    });

    const data = await response.json();
    setAccountLanguage(data.lang);
    console.log("Текущий язык: " + data.lang);
}

async function saveCurrentLanguage(lang) {
    const response = await structoPost('/set_language', {
        body: JSON.stringify({ lang: lang })
    });
    console.log("Изменены языковые настройки на "+lang);
    const data = await response.json();
    console.log("Язык на сервере: ", data.lang);
}
