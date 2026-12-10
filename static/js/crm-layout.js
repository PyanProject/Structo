(() => {
    const menu = document.querySelector(".menu-toggle");
    const navigation = document.getElementById("crm-navigation");
    const narrow = window.matchMedia("(max-width: 48rem)");

    function setMenu(open) {
        navigation.hidden = !open;
        menu.setAttribute("aria-expanded", String(open));
    }

    function syncMenu() {
        menu.hidden = !narrow.matches;
        if (narrow.matches && navigation.contains(document.activeElement)) menu.focus();
        setMenu(!narrow.matches);
    }

    menu.addEventListener("click", () => setMenu(navigation.hidden));
    navigation.addEventListener("keydown", event => {
        if (event.key === "Escape" && narrow.matches) {
            menu.focus();
            setMenu(false);
        }
    });
    narrow.addEventListener("change", syncMenu);
    syncMenu();

    const logout = document.querySelector("[data-crm-logout]");
    logout?.addEventListener("submit", async event => {
        event.preventDefault();
        const button = logout.querySelector("button");
        const status = logout.querySelector("[data-logout-status]");
        button.disabled = true;
        status.textContent = "Выход из аккаунта…";
        try {
            const response = await fetch(logout.action, {
                method: "POST",
                headers: { "X-CSRF-Token": logout.elements.csrf_token.value },
                redirect: "error",
            });
            if (!response.ok || !(await response.json()).success) throw new Error("Logout failed");
            window.location.assign(document.querySelector(".site-link").href);
        } catch {
            status.textContent = "Не удалось выйти из аккаунта. Повторите попытку.";
            button.disabled = false;
            button.focus();
        }
    });
})();
