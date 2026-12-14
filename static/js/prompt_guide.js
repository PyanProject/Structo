// Custom JavaScript for the prompt guide page

// Translations for the prompt guide page
const promptGuideTranslationsW = {
    ru: {
        pageTitle: "Structo - Гайд по промптам",
        guideTitle: "Как писать промпты для генерации 3D-моделей",
        guideDescription: "Опишите один объект одной короткой фразой. Shap-E может обрезать конец длинного промпта.",
        sectionTitle: "Как составить промпт",
        objectTip: "<strong>Назовите объект</strong> в начале фразы. Выберите конкретное слово, например «стул» или «кружка».",
        detailTip: "<strong>Добавьте видимые признаки</strong>, например цвет, форму или отличительную деталь.",
        translationTip: "<strong>Попробуйте английский промпт</strong>, если автоперевод исказил описание. Например, «ручку» кружки переводчик может понять как предмет для письма.",
        examplesTitle: "Примеры промптов",
        example1: "Красный куб",
        example2: "Красная керамическая кружка с одной ручкой",
        example3: "Синий стул с четырьмя ножками и высокой спинкой",
        backButton: "Вернуться на главную",
        version: "alpha v.1.5"
    },
    en: {
        pageTitle: "Structo - Prompt Guide",
        guideTitle: "How to Write Prompts for 3D Model Generation",
        guideDescription: "Describe one object in a short phrase. Shap-E may cut off the end of a long prompt.",
        sectionTitle: "Writing your prompt",
        objectTip: "<strong>Name the object</strong> near the start. Use a specific word like ‘chair’ or ‘mug’.",
        detailTip: "<strong>Add visible features</strong> such as color, shape, or one distinctive part.",
        translationTip: "<strong>Try an English prompt</strong> if automatic translation changes the meaning. For example, the Russian word for a mug handle can be interpreted as ‘pen’.",
        examplesTitle: "Prompt Examples",
        example1: "a red cube",
        example2: "a red ceramic mug with one loop handle",
        example3: "a blue chair with four legs and a tall back",
        backButton: "Back to Main Page",
        version: "alpha v.1.5"
    }
};

getCurrentLanguage();
// Function to set the language
function setLanguage(lang, persist = true) {
    console.log('[DEBUG] Changing language to:', lang);
    const t = promptGuideTranslationsW[lang];
    
    // Update page title
    document.title = t.pageTitle;
    document.documentElement.lang = lang;
    
    // Update main content
    document.getElementById('guide-title').textContent = t.guideTitle;
    document.getElementById('guide-description').textContent = t.guideDescription;
    
    // Update section titles
    const sectionTitles = document.querySelectorAll('.section-title');
    if (sectionTitles.length >= 1) sectionTitles[0].textContent = t.sectionTitle;
    if (sectionTitles.length >= 2) sectionTitles[1].textContent = t.examplesTitle;
    
    // Update feature list
    const featureItems = document.querySelectorAll('.feature-text');
    if (featureItems.length >= 1) featureItems[0].innerHTML = t.objectTip;
    if (featureItems.length >= 2) featureItems[1].innerHTML = t.detailTip;
    if (featureItems.length >= 3) featureItems[2].innerHTML = t.translationTip;
    
    // Update examples
    const exampleTexts = document.querySelectorAll('.example-text');
    if (exampleTexts.length >= 1) exampleTexts[0].textContent = t.example1;
    if (exampleTexts.length >= 2) exampleTexts[1].textContent = t.example2;
    if (exampleTexts.length >= 3) exampleTexts[2].textContent = t.example3;
    
    // Update back button
    const backButton = document.querySelector('.back-button');
    if (backButton) {
        // Keep the SVG icon and update only the text
        const buttonText = backButton.innerHTML.split('</svg>')[1].trim();
        backButton.innerHTML = backButton.innerHTML.replace(buttonText, t.backButton);
    }
    
    const version = document.querySelector('.version');
    if (version) version.textContent = t.version;
    
    // Update active language button
    const langButtons = document.querySelectorAll('.lang-btn');
    langButtons.forEach(btn => {
        btn.classList.remove('active');
        if (btn.textContent.toLowerCase() === lang.toLowerCase()) {
            btn.classList.add('active');
        }
    });

    if (persist) saveCurrentLanguage(lang);
}

document.addEventListener('DOMContentLoaded', function() {
    // Устанавливаем язык по умолчанию на 'ru'
    // setLanguage('ru'); // Удалите или закомментируйте эту строку, чтобы убрать начальный запуск

    // Handle language selection
    const langButtons = document.querySelectorAll('.lang-btn');
    langButtons.forEach(button => {
        button.addEventListener('click', function() {
            const lang = this.textContent.trim().toLowerCase();
            setLanguage(lang);
        });
    });
    
    // Smooth scroll for anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth'
                });
            }
        });
    });
});

async function getCurrentLanguage() {
    const response = await fetch('/set_language', {
        method: 'GET',
        headers: {
            'Content-Type': 'application/json',
        }
    });

    const data = await response.json();
    setLanguage(data.lang, false);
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
