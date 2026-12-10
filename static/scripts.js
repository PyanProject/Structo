// Глобальные переменные
let scene, camera, renderer, controls, loadedModel;
let isModelLoaded = false;
let generationInProgress = false;
let lastGeneratedPrompt = '';
let loadedModelUrl = null;
let refreshModelUrl = null;
let modelLoadSequence = 0;
let generatedModelRequest;
const jobIdPattern = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
const statusPath = jobId => `/generation_progress/${jobId}`;
let generatorStatus = 'checking';

// Идеи для промптов
globallang = "";

const promptIdeas = [
    "Красная сфера с радиусом 1",
    "Голубой куб со стороной 2",
    "Зеленый цилиндр высотой 3 и радиусом 1",
    "Желтая пирамида с основанием 2x2",
    "Фиолетовый тор с внешним радиусом 2 и внутренним 1",
    "Оранжевый конус высотой 3 и радиусом основания 1.5",
    "Радужный додекаэдр с ребром 1",
    "Серебряный икосаэдр с ребром 1",
    "Золотой октаэдр с ребром 1",
    "Кристалл изумруда с огранкой",
    "Деревянная чаша с диаметром 10",
    "Кулон в форме сердца",
    "Ваза с текстурой мрамора",
    "Кольцо с драгоценным камнем",
    "Настольная лампа в стиле арт-деко",
    "Модель человеческого черепа",
    "Фигурка шахматного коня",
    "Модель автомобиля Tesla Cybertruck",
    "Горный пейзаж с озером",
    "Бюст Аристотеля"
];

// Событие загрузки документа
document.addEventListener('DOMContentLoaded', function() {
    pollGeneratorStatus();
    // Инициализация сцены Three.js
    initScene();
    
    // Добавляем обработчики событий
    setupEventListeners();
    

    // Проверяем наличие предыдущей генерации
    checkForPreviousGeneration();
    
    // Показываем случайную идею для промпта
    showRandomIdea();

    // Функция для получения текущего языка при загрузке страницы
    getCurrentLanguage();

    const loader = document.getElementById('loader-overlay');
    if (loader) {
        // Принудительно скрываем loader через 3.5 секунды
        setTimeout(() => {
            loader.style.display = 'none';
        }, 3700);
    }

});

// После загрузки DOM проверяем возможную генерацию
document.addEventListener('DOMContentLoaded', async () => {
    // Показываем анимацию загрузки
    const loaderOverlay = document.getElementById('loader-overlay');
    if (loaderOverlay) {
        loaderOverlay.style.display = 'flex';
    }
    
    // Скрываем анимацию загрузки через 3 секунды
    setTimeout(() => {
        if (loaderOverlay) {
            loaderOverlay.style.opacity = '0';
            setTimeout(() => {
                loaderOverlay.style.display = 'none';
            }, 500);
        }
    }, 3000);
});

// Функция для отображения случайной идеи промпта
function showRandomIdea() {
    const ideas = [
        "Красная сфера с радиусом 1",
        "Синий куб со стороной 2",
        "Кулон в виде сердца",
        "Кольцо с украшением",
        "Зеленая ваза с узором",
        "Игрушечная машинка",
        "Кресло в стиле минимализм",
        "Настольная лампа",
        "Робот с антенной на голове",
        "Ракета с соплами"
    ];
    
    const randomIndex = Math.floor(Math.random() * ideas.length);
    document.getElementById('idea-text').textContent = ideas[randomIndex];
}

// Инициализация 3D сцены
function initScene() {
    const resultBox = document.getElementById('result-box');
    
    // Создаем сцену
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x252525);
    
    // Создаем камеру
    camera = new THREE.PerspectiveCamera(75, resultBox.clientWidth / resultBox.clientHeight, 0.1, 1000);
    camera.position.z = 5;
    
    // Создаем рендерер
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(resultBox.clientWidth, resultBox.clientHeight);
    resultBox.appendChild(renderer.domElement);
    
    // Добавляем управление камерой
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.25;
    
    // Добавляем освещение
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
    scene.add(ambientLight);
    
    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
    directionalLight.position.set(1, 1, 1);
    scene.add(directionalLight);
    
    // Начинаем рендеринг
    animate();
    
    // Обработка изменения размера окна
    window.addEventListener('resize', onWindowResize, false);
}

// Анимация сцены
function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}

// Обработка изменения размера окна
function onWindowResize() {
    const resultBox = document.getElementById('result-box');
    camera.aspect = resultBox.clientWidth / resultBox.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(resultBox.clientWidth, resultBox.clientHeight);
}

// Настройка обработчиков событий
function setupEventListeners() {
    // Обработчик кнопки генерации
    const generateButton = document.getElementById('generate-button');
    const promptInput = document.getElementById('search-input');
    const savedJob = document.getElementById('saved-generation-job');
    savedJob?.addEventListener('change', updateGenerationLink);
    document.getElementById('refresh-button')?.addEventListener('click', () => {
        if (refreshModelUrl) loadModelWithRetry(`${refreshModelUrl}?t=${Date.now()}`);
    });

    

    if (generateButton) {
        generateButton.addEventListener('click', async function() {
            const prompt = promptInput.value.trim();
            await generateModel(prompt);
        });
    }
    
    // Обработка нажатия Enter в поле ввода
    const searchInput = document.getElementById('search-input');
    if (searchInput) {
        searchInput.addEventListener('keypress', async function(e) {
            if (e.key === 'Enter') {
                const prompt = searchInput.value.trim();
                await generateModel(prompt);
            }
        });
    }
    
    // Обработчик клика по идее для копирования в input
    const ideaText = document.getElementById('idea-text');
    if (ideaText) {
        ideaText.addEventListener('click', async function() {
            const ideaText = promptIdeas[Math.floor(Math.random() * promptIdeas.length)];
            promptInput.value = ideaText;
            await generateModel(ideaText);
        });
    }
}

async function pollGeneratorStatus() {
    let status = 'unknown';
    try {
        const response = await fetch('/check_generator_status', { signal: AbortSignal.timeout(5000) });
        if (response.ok) {
            const worker = await response.json();
            if (worker.heartbeat === 'fresh' && ['available', 'busy'].includes(worker.status)) {
                status = worker.status;
            } else if (worker.status === 'offline') {
                if (worker.heartbeat === 'missing') status = 'missing';
                if (worker.heartbeat === 'stale') status = 'stale';
            }
        }
    } catch {
        // Worker status is informational. Job submission and tracking use their own requests.
    }
    generatorStatus = status;
    renderGeneratorStatus();
    setTimeout(pollGeneratorStatus, 10000);
}

function renderGeneratorStatus() {
    const messages = {
        checking: ['Проверяем состояние GPU-воркера…', 'Checking GPU worker status…'],
        available: ['GPU-воркер готов к работе.', 'GPU worker is available.'],
        busy: ['GPU-воркер занят. Новые задачи добавляются в очередь.', 'GPU worker is busy. New jobs will be queued.'],
        missing: ['GPU-воркер ещё не связывался с сервером. Задачи можно поставить в очередь.',
            'The GPU worker has not contacted the server yet. You can still queue jobs.'],
        stale: ['GPU-воркер давно не связывался с сервером. Задачи можно поставить в очередь.',
            'The GPU worker has stopped checking in. You can still queue jobs.'],
        unknown: ['Не удалось проверить состояние GPU-воркера.', 'Could not check GPU worker status.']
    };
    const element = document.getElementById('generator-status');
    const message = messages[generatorStatus][globallang === 'en' ? 1 : 0];
    if (element.textContent !== message) element.textContent = message;
}

function pendingGenerationId() {
    const savedStatus = sessionStorage.getItem('generationStatusUrl');
    const jobId = savedStatus?.split('/').pop();
    return jobIdPattern.test(jobId) && savedStatus === statusPath(jobId) ? jobId : null;
}

function savedGenerationIds() {
    const stored = sessionStorage.getItem('savedGenerationIds') || '';
    return new Set(stored.split(',').filter(id => jobIdPattern.test(id)));
}

function updateGenerationLink() {
    const id = document.getElementById('saved-generation-job').value;
    document.getElementById('resume-generation').href = jobIdPattern.test(id) ? `/generate?job=${id}` : '/generate';
}

function updateSavedGenerations(jobId, keep = true) {
    const ids = savedGenerationIds();
    if (jobId) {
        if (keep) ids.add(jobId);
        else ids.delete(jobId);
        sessionStorage.setItem('savedGenerationIds', [...ids].join(','));
    }
    const selector = document.getElementById('saved-generation-job');
    const selected = selector.value;
    selector.replaceChildren(...[...ids].reverse().map(id => {
        const option = document.createElement('option');
        option.value = id;
        option.textContent = id;
        return option;
    }));
    if (ids.has(selected)) selector.value = selected;
    document.getElementById('saved-generation-jobs').hidden = ids.size === 0;
    updateGenerationLink();
}

function checkForPreviousGeneration() {
    const selected = new URLSearchParams(window.location.search).get('job');
    const current = pendingGenerationId();
    const jobId = jobIdPattern.test(selected) ? selected : current;
    updateSavedGenerations(current);
    if (selected !== null) window.history.replaceState(null, '', '/generate');
    if (jobId) {
        generateModel('', jobId);
        return;
    }
    const saved = sessionStorage.getItem('lastModelUrl') ?? localStorage.getItem('lastModelUrl');
    const model = localModelUrl(saved);
    if (model) loadModelWithRetry(model.pathname);
}

function pollDelay(ms, signal) {
    return new Promise(resolve => {
        const finish = () => {
            clearTimeout(timer);
            signal.removeEventListener('abort', finish);
            resolve();
        };
        const timer = setTimeout(finish, ms);
        signal.addEventListener('abort', finish, { once: true });
    });
}

async function generateModel(prompt, jobId = null) {
    if (generationInProgress) return;
    const message = (ru, en) => globallang === 'en' ? en : ru;
    if (!jobId && !prompt.trim()) {
        showError(message('Введите описание модели.', 'Enter a model prompt.'));
        return;
    }

    generationInProgress = true;
    const button = document.getElementById('generate-button');
    const progress = document.getElementById('progress-container');
    const text = document.getElementById('progress-text');
    const pause = document.getElementById('pause-generation');
    const tracking = new AbortController();
    pause.onclick = () => tracking.abort();
    button.disabled = true;
    updateSavedGenerations();
    document.getElementById('error-message').style.display = 'none';
    document.getElementById('download-button').style.display = 'none';
    setRefreshModel(null);
    setModelLoadStatus('');
    lastGeneratedPrompt = '';
    modelLoadSequence++;
    generatedModelRequest?.abort();
    removeLoadedModel();
    progress.style.display = 'block';
    text.textContent = jobId
        ? message('Проверка состояния задачи…', 'Checking job status…')
        : message('Отправка запроса…', 'Submitting job…');

    try {
        if (!jobId) {
            const response = await structoPost('/generate_model', { body: JSON.stringify({ prompt }) });
            const job = await response.json();
            if (!response.ok) throw new Error(job.message);
            if (!jobIdPattern.test(job.job_id) || job.status_url !== statusPath(job.job_id)) throw new Error();
            jobId = job.job_id;
        }
        sessionStorage.setItem('generationStatusUrl', statusPath(jobId));
        updateSavedGenerations(jobId);
        pause.hidden = false;

        let failures = 0;
        while (!tracking.signal.aborted) {
            const signal = AbortSignal.any([tracking.signal, AbortSignal.timeout(5000)]);
            const response = await fetch(statusPath(jobId), { signal }).catch(() => null);
            const job = response?.ok ? await response.json().catch(() => null) : null;
            if (tracking.signal.aborted) break;
            if (!response || response.status >= 500 || [408, 429].includes(response.status)
                || (response.ok && (job?.job_id !== jobId
                    || !['queued', 'running', 'succeeded', 'failed'].includes(job.status)))) {
                if (++failures === 5) {
                    throw new Error(message(
                        'Сервис состояния недоступен. Отслеживание можно возобновить из списка сохранённых задач.',
                        'Job status is unavailable. Select the saved job to resume tracking.'
                    ));
                }
                text.textContent = message('Повторная проверка состояния…', 'Reconnecting to job status…');
                await pollDelay(1000 * 2 ** (failures - 1), tracking.signal);
                continue;
            }
            if (response.status === 401) {
                throw new Error(message('Войдите, чтобы продолжить просмотр задачи.', 'Sign in to resume tracking the job.'));
            }
            if (response.status === 404) {
                updateSavedGenerations(jobId, false);
                throw new Error(message('Задача не найдена.', 'Job not found.'));
            }
            if (!response.ok) throw new Error();
            failures = 0;

            if (job.status === 'succeeded') {
                const model = localModelUrl(job.model_url);
                if (!model) throw new Error();
                updateSavedGenerations(jobId, false);
                lastGeneratedPrompt = job.prompt;
                sessionStorage.setItem('lastModelUrl', model.pathname);
                localStorage.setItem('lastModelUrl', model.pathname);
                loadModelWithRetry(model.pathname);
                return;
            }
            if (job.status === 'failed') {
                updateSavedGenerations(jobId, false);
                throw new Error(message('Не удалось создать модель.', 'Generation failed.'));
            }
            text.textContent = job.status === 'running'
                ? message('Создание модели…', 'Generating model…')
                : message('Ожидание в очереди…', 'Waiting in queue…');
            await pollDelay(2000, tracking.signal);
        }
        showError(message('Отслеживание приостановлено. Задача сохранена.', 'Tracking paused. The job is saved.'));
    } catch (error) {
        showError(error.message || message('Не удалось получить состояние задачи.', 'Could not retrieve job status.'));
    } finally {
        generationInProgress = false;
        progress.style.display = 'none';
        text.textContent = '';
        button.disabled = false;
        pause.hidden = true;
        pause.onclick = null;
        sessionStorage.removeItem('generationStatusUrl');
        updateSavedGenerations();
    }
}

function localModelUrl(value) {
    try {
        const url = new URL(value, window.location.origin);
        if (url.origin === window.location.origin && /^\/models\/[a-z0-9_-]+\.obj$/i.test(url.pathname) &&
            !url.username && !url.password && !url.hash) {
            return url;
        }
    } catch {
        return null;
    }
    return null;
}

function loadModelWithRetry(modelUrl, maxRetries = 3) {
    const sequence = ++modelLoadSequence;
    generatedModelRequest?.abort();
    const url = localModelUrl(modelUrl);
    if (!url) {
        showError('Некорректный адрес модели');
        return;
    }
    modelUrl = url.pathname + url.search;
    setRefreshModel(null);
    setModelLoadStatus(globallang === 'en' ? 'Loading model…' : 'Загрузка модели…');

    let retries = 0;
    
    // Сразу скрываем сообщение об ошибке при любой попытке загрузки модели
    const errorElement = document.getElementById('error-message');
    if (errorElement) {
        errorElement.style.display = 'none';
    }
    
    function attemptLoad() {
        if (sequence !== modelLoadSequence) return;
        console.log(`Попытка загрузки модели ${retries + 1}/${maxRetries + 1}`);
        console.log('URL модели для загрузки:', modelUrl);
        
        const generated = GeneratedOBJLoader.matches(modelUrl);
        const loader = generated ? new GeneratedOBJLoader() : new CustomOBJLoader();
        const request = generated ? new AbortController() : null;
        generatedModelRequest = request;
        
        // Загружаем модель
        loader.load(
            modelUrl,
            // Обработчик успешной загрузки
            (object) => {
                if (sequence !== modelLoadSequence) {
                    disposeModel(object);
                    return;
                }
                console.log('Модель успешно загружена');
                
                // Удаляем старую модель, если есть
                removeLoadedModel();
                
                // Устанавливаем смещение для центрирования объекта
                const box = new THREE.Box3().setFromObject(object);
                const center = box.getCenter(new THREE.Vector3());

                // Нормализуем размер объекта
                const size = box.getSize(new THREE.Vector3());
                const maxDim = Math.max(size.x, size.y, size.z);
                const scale = maxDim > 2 ? 2 / maxDim : 1;
                object.scale.setScalar(scale);
                object.position.copy(center).multiplyScalar(-scale);
                
                // Применяем материал к объекту с учетом вершинных цветов
                if (!generated) object.traverse((child) => {
                    if (child instanceof THREE.Mesh) {
                        // Проверяем наличие вершинных цветов
                        if (child.geometry.hasAttribute('color')) {
                            console.log('Обнаружены вершинные цвета, применяем их');
                            const material = new THREE.MeshPhongMaterial({
                                vertexColors: true,
                                specular: 0x111111,
                                shininess: 25
                            });
                            child.material = material;
                        } else {
                            console.log('Вершинные цвета не обнаружены, применяем стандартный материал');
                            const material = new THREE.MeshPhongMaterial({
                                color: 0xaaaaaa,
                                specular: 0x111111,
                                shininess: 25
                            });
                            child.material = material;
                        }
                        
                        // Добавляем нормали, если их нет
                        if (!child.geometry.hasAttribute('normal')) {
                            child.geometry.computeVertexNormals();
                        }
                    }
                });
                
                // Добавляем объект в сцену
                scene.add(object);
                loadedModel = object;
                isModelLoaded = true;
                loadedModelUrl = url.pathname;
                sessionStorage.setItem('lastModelUrl', loadedModelUrl);
                setRefreshModel(loadedModelUrl);
                setModelLoadStatus(globallang === 'en' ? 'Model loaded.' : 'Модель загружена.');
                
                // Сбрасываем камеру
                resetCamera();
                
                // Обновляем рендер
                renderer.render(scene, camera);
                
                // Скрываем сообщение об ошибке
                const errorMessage = document.getElementById('error-message');
                if (errorMessage) {
                    errorMessage.style.display = 'none';
                }
                
                // Принудительно скрываем прогресс-контейнер
                const progressContainer = document.getElementById('progress-container');
                if (progressContainer) {
                    progressContainer.style.display = 'none';
                }
                
                // Показываем кнопку скачивания
                const downloadBtn = document.getElementById('download-button');
                if (downloadBtn) {
                    downloadBtn.style.display = 'flex';
                }
                
            },
            // Обработчик прогресса
            (xhr) => {
                console.log(`${(xhr.loaded / xhr.total * 100).toFixed(2)}% загружено`);
            },
            // Обработчик ошибок
            (error) => {
                if (sequence !== modelLoadSequence) return;
                console.error('Ошибка при загрузке модели:', error);
                
                if (retries < maxRetries) {
                    retries++;
                    console.log(`Повторная попытка ${retries}/${maxRetries}`);
                    setTimeout(attemptLoad, 3000);
                } else {
                    console.error('Превышено число попыток загрузки модели');
                    
                    setRefreshModel(url.pathname);
                    setModelLoadStatus(globallang === 'en' ? 'Could not load the model.' : 'Не удалось загрузить модель.');
                }
            },
            request?.signal
        );
    }
    
    // Начинаем первую попытку загрузки
    attemptLoad();
}

function setModelLoadStatus(message) {
    const status = document.getElementById('model-load-status');
    if (status) status.textContent = message;
}

function setRefreshModel(modelUrl) {
    refreshModelUrl = modelUrl;
    const button = document.getElementById('refresh-button');
    if (button) button.disabled = !modelUrl;
}

function resetCamera() {
    if (camera && controls) fitModel(camera, controls, loadedModel);
}

function removeLoadedModel() {
    loadedModelUrl = null;
    if (isModelLoaded && loadedModel) {
        scene.remove(loadedModel);
        disposeModel(loadedModel);
        loadedModel = null;
        isModelLoaded = false;
    }
}

function downloadModel() {
    const modelUrl = loadedModelUrl;
    if (!modelUrl) return;
    const sequence = modelLoadSequence;
    const filename = modelUrl.split('/').pop();
    return chooseModelFormat(filename, lastGeneratedPrompt, () =>
        sequence === modelLoadSequence && modelUrl === loadedModelUrl);
}

// Функция для отображения ошибки
function showError(message) {
    const errorMessage = document.getElementById('error-message');
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
}

// Переключение на форму регистрации
function switchToRegister() {
    document.getElementById('login-form').style.display = 'none';
    document.getElementById('error-message-modal-reg').style.display = 'none';
    document.getElementById('register-form').style.display = 'block';
    if (globallang == "ru"){
        document.getElementById('modal-title').innerText = 'Регистрация';
        document.getElementById('register-username').placeholder = 'Логин';
        document.getElementById('register-password').placeholder = 'Пароль';
        document.getElementById('register-password-confirm').placeholder = 'Повторите пароль';
        document.getElementById('register-email').placeholder = 'E-mail';
    } else {
        document.getElementById('modal-title').innerText = 'Registration';
        document.getElementById('register-username').placeholder = 'Login';
        document.getElementById('register-password').placeholder = 'Password';
        document.getElementById('register-password-confirm').placeholder = 'Confirm password';
        document.getElementById('register-email').placeholder = 'E-mail';
    }
}

// Закрытие модального окна
function closeModal() {
    document.getElementById('modal-overlay').style.display = 'none';
    document.getElementById('login-form').style.display = 'block';
    document.getElementById('register-form').style.display = 'none';
    document.getElementById('modal-title').innerText = 'Вход';
    
    // Очистка полей формы
    document.getElementById('login-username').value = '';
    document.getElementById('login-password').value = '';
    document.getElementById('register-username').value = '';
    document.getElementById('register-password').value = '';
    document.getElementById('register-password-confirm').value = '';
    document.getElementById('register-email').value = '';
    document.getElementById('remember-me').checked = false;
    document.getElementById('error-message-modal-log').style.display = 'none';
    document.getElementById('error-message-modal-reg').style.display = 'none';
}

// Переключение на форму логина
function switchToLogin() {
    document.getElementById('register-form').style.display = 'none';
    document.getElementById('error-message-modal-log').style.display = 'none';
    document.getElementById('login-form').style.display = 'block';
    if (globallang == "ru"){
        document.getElementById('modal-title').innerText = 'Вход';
        document.getElementById('login-username').placeholder = 'Логин';
        document.getElementById('login-password').placeholder = 'Пароль';
    } else {
        document.getElementById('modal-title').innerText = 'Sign in';
        document.getElementById('login-username').placeholder = 'Login';
        document.getElementById('login-password').placeholder = 'Password';
    }
    
}

// Обновляем UI после логина
function submitLogin() {
    const username = document.getElementById('login-username').value;
    const password = document.getElementById('login-password').value;
    const rememberMe = document.getElementById('remember-me').checked;
    const message = document.getElementById('error-message-modal-log');
    const russian = globallang === 'ru';
    const unavailable = russian ? 'Не удалось войти. Обновите страницу.' : 'Sign-in failed. Reload the page.';

    function showLoginError(text) {
        message.style.display = 'block';
        message.textContent = text;
    }

    structoPost('/auth', {
        body: JSON.stringify({ action: 'login', username, password, remember_me: rememberMe }),
    }).then(response => {
        if (response.ok) {
            window.location.reload();
        } else if (response.status === 429) {
            showLoginError(russian ? 'Слишком много попыток. Попробуйте позже.' : 'Too many attempts. Try again later.');
        } else if (response.status === 401) {
            showLoginError(russian ? 'Неверный логин или пароль' : 'Incorrect login or password');
        } else {
            showLoginError(unavailable);
        }
    }).catch(() => showLoginError(unavailable));
}

function submitRegister() {
    const message = document.getElementById('error-message-modal-reg');
    message.style.display = 'block';
    message.textContent = globallang === 'ru'
        ? 'Регистрация по email отключена в локальной версии.'
        : 'Email registration is disabled in this local prototype.';
}

// Открытие модального окна
function openModal() {
    document.getElementById('modal-overlay').style.display = 'flex';
    if (globallang == "ru"){
        document.getElementById('modal-title').innerText = 'Вход';
        document.getElementById('login-username').placeholder = 'Логин';
        document.getElementById('login-password').placeholder = 'Пароль';
    } else {
        document.getElementById('modal-title').innerText = 'Sign in';
        document.getElementById('login-username').placeholder = 'Login';
        document.getElementById('login-password').placeholder = 'Password';
    }
}

// Словарь для переводов
const translations = {
    ru: {
        ideaLabel: "Идея:",
        ideaText: "Красная сфера с радиусом 1",
        promptGuide: "Гайд по промптам",
        downloadButton: "Скачать 3D модель",
        profileButton: "Личный кабинет",
        logoutButton: "Выйти",
        searchPlaceholder: "Введите промпт...",
        generateButton: "Генерировать",
        accountLink: "Аккаунт",
        myAccount: "Мой кабинет",
        modalTitle: "Вход",
        loginButton: "Войти",
        registerButton: "Зарегистрироваться",
        backButton: "Назад",
        rememberLabel: "Запомнить меня",
        forgotLink: "Забыли пароль?",
        subsLink: "Подписки"
    },
    en: {
        ideaLabel: "Idea:",
        ideaText: "Red sphere with radius 1",
        promptGuide: "Prompt Guide",
        downloadButton: "Download 3D Model",
        profileButton: "Profile",
        logoutButton: "Logout",
        searchPlaceholder: "Enter prompt...",
        generateButton: "Generate",
        accountLink: "Account",
        myAccount: "My Account",
        modalTitle: "Login",
        loginButton: "Sign In",
        registerButton: "Register",
        backButton: "Back",
        rememberLabel: "Remember me",
        forgotLink: "Forgot password?",
        subsLink: "Subscriptions"
    }
};

// Функция для установки языка
function setLanguage(lang, persist = true) {
    console.log('[DEBUG] Смена языка на:', lang);
    const t = translations[lang] || translations.ru;
    globallang = lang;
    document.documentElement.lang = lang;
    renderGeneratorStatus();
    console.log("Установлен язык в глобальную переменную: " + globallang);
    
    // Обновляем тексты
    document.getElementById('idea-label').textContent = t.ideaLabel;
    document.getElementById('idea-text').textContent = t.ideaText;
    
    // Гайд по промптам
    const promptGuide = document.querySelector('.prompt-guide');
    if (promptGuide) promptGuide.textContent = t.promptGuide;
    
    // Поле ввода и кнопки
    document.getElementById('search-input').placeholder = t.searchPlaceholder;
    
    // Элементы модального окна
    document.getElementById('modal-title').textContent = t.modalTitle;
    document.getElementById('login-button').textContent = t.loginButton;
    document.getElementById('switch-to-register').textContent = t.registerButton;
    document.getElementById('register-button').textContent = t.registerButton;
    document.getElementById('switch-to-login').textContent = t.backButton;
    document.getElementById('remember-label').textContent = t.rememberLabel;
    document.getElementById('forgot-link').textContent = t.forgotLink;
    document.getElementById('subs-link').textContent = t.subsLink;
    
    // Проверяем, существуют ли эти элементы для выпадающего меню
    const profileButton = document.getElementById('profile-button');
    const logoutButton = document.getElementById('logout-button');
    
    if (profileButton) profileButton.textContent = t.profileButton;
    if (logoutButton) logoutButton.textContent = t.logoutButton;
    
    // Обновляем ссылку на аккаунт
    const accountLink = document.getElementById('account-link');
    if (accountLink) {
        // Если пользователь авторизован, показываем "Мой кабинет"/"My Account"
        if (accountLink.getAttribute('data-authenticated') === 'true') {
            accountLink.textContent = t.myAccount;
        } else if (accountLink.textContent === 'Аккаунт' || accountLink.textContent === 'Account') {
            accountLink.textContent = t.accountLink;
        }
    }

    // Отправляем выбор языка на сервер
    const preference = persist ? structoPost('/set_language', {
        body: JSON.stringify({ lang }),
    }) : Promise.resolve();
    preference.catch(error => console.error('Ошибка при смене языка:', error));
}

// Функция для открытия модального окна восстановления пароля
function openRecoveryModal() {
    const modal = document.getElementById('password-recovery-modal');
    modal.style.display = 'flex';
    setTimeout(() => {
        modal.classList.add('active');
    }, 10);
    
    // Закрываем окно авторизации
    document.getElementById('modal-overlay').style.display = 'none';
    if (globallang == "ru") {
        document.getElementById('password-recovery-title').textContent = "Восстановление пароля";
        document.getElementById('password-recovery-message').textContent = "Введите ваш никнейм для восстановления пароля";
        document.getElementById('recovery-username').placeholder = "Никнейм";
        document.getElementById('password-recovery-button').textContent = "Восстановить пароль";
    }   else {
        document.getElementById('password-recovery-title').textContent = "Password recovery";
        document.getElementById('password-recovery-message').textContent = "Enter your nickname to recover your password";
        document.getElementById('recovery-username').placeholder = "Nickname";
        document.getElementById('password-recovery-button').textContent = "Recover password";
    }
}

// Функция для закрытия модального окна восстановления пароля
function closeRecoveryModal() {
    const modal = document.getElementById('password-recovery-modal');
    document.getElementById('correct-message-modal-recovery').style.display = 'none';
    modal.classList.remove('active');
    document.getElementById('error-message-modal-log').style.display = 'none';
    document.getElementById('error-message-modal-reg').style.display = 'none';
    setTimeout(() => {
        modal.style.display = 'none';
    }, 300);
}

// Функция для отправки запроса на восстановление пароля
function submitPasswordRecovery() {
    const message = document.getElementById('error-message-modal-recovery');
    message.style.display = 'block';
    message.textContent = globallang === 'ru'
        ? 'Восстановление по email отключено в локальной версии.'
        : 'Email recovery is disabled in this local prototype.';
}

// Обновляем обработчик для ссылки "Забыли пароль?"
document.addEventListener('DOMContentLoaded', function() {
    const forgotLink = document.getElementById('forgot-link');
    if (forgotLink) {
        forgotLink.onclick = function(e) {
            e.preventDefault();
            openRecoveryModal();
        };
    }
});

async function getCurrentLanguage(need_update = "True") {

    const response = await fetch('/set_language', {
        method: 'GET',
        headers: {
            'Content-Type': 'application/json',
        }
    });
    const data = await response.json();
    const lang = data.lang;
    
    if (need_update == "True") {
        setTimeout(() => {
            setLanguage(lang, false);
        }, 500);
    }
}

