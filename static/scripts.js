// Глобальные переменные
let scene, camera, renderer, controls, loadedModel;
let isModelLoaded = false;
let submittingGeneration = false;
let trackGenerations = false;
let generationStateKnown = false;
let activeGeneration = false;
let currentGeneration = null;
let generationTimer;
let generationRequest;
let generationFailures = 0;
let generationChannel;
let lastGeneratedPrompt = '';
let loadedModelUrl = null;
let refreshModelUrl = null;
let modelLoadSequence = 0;
let generatedModelRequest;
const jobIdPattern = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
let generatorStatus = 'checking';
const activeGenerationStates = ['queued', 'running'];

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
    

    startGenerationTracking();
    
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
            if (generateButton.disabled) return;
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
        checking: ['Проверяем доступность генератора…', 'Checking generator availability…'],
        available: ['Генератор готов к работе.', 'Generator ready.'],
        busy: ['Генератор занят. Новые задачи добавятся в очередь.', 'Generator busy. New jobs will be queued.'],
        missing: ['Генератор пока недоступен. Задачи можно добавить в очередь.', 'Generator offline. You can still queue jobs.'],
        stale: ['Генератор временно недоступен. Задачи можно добавить в очередь.', 'Generator temporarily offline. You can still queue jobs.'],
        unknown: ['Не удалось проверить доступность генератора.', 'Could not check generator availability.']
    };
    const element = document.getElementById('generator-status');
    element.dataset.state = generatorStatus;
    const message = messages[generatorStatus][globallang === 'en' ? 1 : 0];
    if (element.textContent !== message) element.textContent = message;
}

function generationMessage(ru, en) {
    return globallang === 'en' ? en : ru;
}

function artifactSizeErrorMessage() {
    return generationMessage('Модель превышает лимит 64 МиБ. Попробуйте запросить более простую форму.',
        'The model exceeds the 64 MiB limit. Try describing a simpler shape.');
}

function paintGenerationProgress(message = '') {
    document.getElementById('progress-text').textContent = message;
    document.getElementById('progress-container').style.display = message ? 'block' : 'none';
}

function updateGenerationControls() {
    document.getElementById('generate-button').disabled =
        submittingGeneration || activeGeneration || (trackGenerations && !generationStateKnown);
    document.getElementById('search-input').disabled = submittingGeneration || activeGeneration;
}

function clearGenerationResult() {
    document.getElementById('download-button').style.display = 'none';
    setRefreshModel(null);
    setModelLoadStatus('');
    lastGeneratedPrompt = '';
    modelLoadSequence++;
    generatedModelRequest?.abort();
    removeLoadedModel();
}

function renderCurrentGeneration({ active, job }) {
    const previous = currentGeneration;
    currentGeneration = job;
    generationStateKnown = true;
    activeGeneration = active;
    updateGenerationControls();
    if (previous?.job_id !== job?.job_id) clearGenerationResult();
    if (active) {
        if (previous?.job_id !== job.job_id || previous.status === 'failed') {
            document.getElementById('error-message').style.display = 'none';
        }
        paintGenerationProgress(job.status === 'running'
            ? generationMessage('Создание модели…', 'Generating model…')
            : generationMessage('Ожидание в очереди…', 'Waiting in queue…'));
        return;
    }
    paintGenerationProgress();
    if (previous?.job_id === job?.job_id && previous?.status === job?.status
        && previous?.error_code === job?.error_code) return;
    if (job?.status === 'failed') {
        const message = job.error_code === 'artifact_too_large'
            ? artifactSizeErrorMessage()
            : generationMessage('Не удалось создать модель.', 'Generation failed.');
        showError(message);
    } else if (job?.status === 'succeeded') {
        const model = localModelUrl(job.model_url);
        if (model) {
            lastGeneratedPrompt = job.prompt;
            loadModelWithRetry(model.pathname);
        } else {
            showError(generationMessage('Не удалось открыть модель.', 'Could not open the model.'));
        }
    }
}

function validGenerationSnapshot(data) {
    if (data?.job === null) return data.active === false;
    const job = data?.job;
    return jobIdPattern.test(job?.job_id) && typeof job.prompt === 'string'
        && (data.active === true ? activeGenerationStates.includes(job.status)
            : data.active === false && ['succeeded', 'failed'].includes(job.status));
}

function stopGenerationRead() {
    clearTimeout(generationTimer);
    generationRequest?.abort();
    generationRequest = null;
}

async function refreshGeneration() {
    stopGenerationRead();
    if (!trackGenerations || submittingGeneration || document.hidden) return;
    const request = new AbortController();
    generationRequest = request;
    try {
        const response = await fetch('/generation_current', {
            signal: AbortSignal.any([request.signal, AbortSignal.timeout(5000)]),
        });
        if (generationRequest !== request) return;
        if (response.status === 401) {
            trackGenerations = false;
            activeGeneration = false;
            currentGeneration = null;
            clearGenerationResult();
            paintGenerationProgress();
            showError(generationMessage('Войдите, чтобы проверить генерацию.', 'Sign in to check the generation.'));
            updateGenerationControls();
            return;
        }
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (generationRequest !== request) return;
        if (!validGenerationSnapshot(data)) throw new Error();
        generationFailures = 0;
        renderCurrentGeneration(data);
    } catch {
        if (generationRequest !== request) return;
        generationStateKnown = false;
        generationFailures++;
        updateGenerationControls();
        paintGenerationProgress(generationMessage('Нет связи. Проверяем состояние повторно…', 'Connection interrupted. Checking again…'));
    } finally {
        if (generationRequest === request) {
            generationRequest = null;
            if (trackGenerations && !document.hidden) {
                const delay = generationFailures ? 1000 * 2 ** Math.min(generationFailures - 1, 4)
                    : activeGeneration ? 2000 : 15000;
                generationTimer = setTimeout(refreshGeneration, delay);
            }
        }
    }
}

function startGenerationTracking() {
    trackGenerations = document.getElementById('account-link')?.dataset?.authenticated === 'true';
    updateGenerationControls();
    if (!trackGenerations) return;
    if (typeof BroadcastChannel === 'function') {
        generationChannel = new BroadcastChannel('structo-generation');
        generationChannel.onmessage = refreshGeneration;
    }
    document.addEventListener('visibilitychange', refreshGeneration);
    window.addEventListener('online', refreshGeneration);
    window.addEventListener('focus', refreshGeneration);
    paintGenerationProgress(generationMessage('Проверяем состояние задачи…', 'Checking generation status…'));
    refreshGeneration();
}

async function generateModel(prompt) {
    if (submittingGeneration || activeGeneration || (trackGenerations && !generationStateKnown)) return;
    if (!prompt.trim()) {
        showError(generationMessage('Введите описание модели.', 'Enter a model prompt.'));
        return;
    }
    submittingGeneration = true;
    stopGenerationRead();
    updateGenerationControls();
    downloadStatus('');
    document.getElementById('error-message').style.display = 'none';
    paintGenerationProgress(generationMessage('Отправляем запрос…', 'Submitting the request…'));
    try {
        const idempotencyKey = crypto.randomUUID();
        const send = () => structoPost('/generate_model', {
            body: JSON.stringify({ prompt }), idempotencyKey, signal: AbortSignal.timeout(15000),
        });
        const response = await send().catch(() => null) ?? await send();
        const job = await response.json();
        if (response.status === 409 && job.code === 'active_job_exists'
            && validGenerationSnapshot({ active: true, job: job.job })) {
            renderCurrentGeneration({ active: true, job: job.job });
            showError(generationMessage(job.message, 'You already have an active generation. Wait for it to finish.'));
        } else if (!response.ok) {
            throw new Error(job.message);
        } else if (validGenerationSnapshot({ active: true, job: { ...job, prompt } })) {
            renderCurrentGeneration({ active: true, job: { ...job, prompt } });
        }
        generationChannel?.postMessage('refresh');
    } catch (error) {
        showError(error.message || generationMessage('Не удалось отправить запрос.', 'Could not submit the request.'));
        if (trackGenerations) generationStateKnown = false;
    } finally {
        submittingGeneration = false;
        updateGenerationControls();
        if (trackGenerations) refreshGeneration();
        else paintGenerationProgress();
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
                setRefreshModel(loadedModelUrl);
                setModelLoadStatus(globallang === 'en' ? 'Model ready.' : 'Модель готова.');
                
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
    if (currentGeneration?.status === 'failed' && currentGeneration.error_code === 'artifact_too_large') {
        document.getElementById('error-message').textContent = artifactSizeErrorMessage();
    }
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
    if (accountLink && accountLink.dataset.authenticated !== 'true') accountLink.textContent = t.accountLink;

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

