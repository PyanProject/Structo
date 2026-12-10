(() => {
    const page = document.querySelector("[data-crm-refresh]");
    if (!page) return;

    const interval = Number(page.dataset.refreshInterval) * 1000;
    const status = page.querySelector("[data-refresh-error]");
    const loading = page.querySelector("[data-refresh-loading]");
    const regions = [...page.querySelectorAll("[data-refresh-region]")];
    let refreshing = false;

    function updateRegions(updatedPage) {
        const updates = new Map([...updatedPage.querySelectorAll("[data-refresh-region]")]
            .map(region => [region.dataset.refreshRegion, region]));
        if (regions.some(region => !updates.has(region.dataset.refreshRegion))) {
            throw new Error("Missing CRM refresh data");
        }

        const focused = document.activeElement;
        const focusKey = focused?.dataset.refreshFocus;
        const focusRegion = regions.find(region => region.contains(focused));
        for (const region of regions) {
            const update = updates.get(region.dataset.refreshRegion);
            if (region.hasAttribute("data-refresh-visibility")) {
                region.hidden = update.hidden;
            } else if (region.innerHTML !== update.innerHTML) {
                region.replaceChildren(...update.childNodes);
            }
        }
        if (focusRegion && (!focused.isConnected || focusRegion.hidden)) {
            const nextFocus = focusKey && [...focusRegion.querySelectorAll("[data-refresh-focus]")]
                .find(element => element.dataset.refreshFocus === focusKey);
            ((!focusRegion.hidden && nextFocus) || document.querySelector("[data-refresh-fallback]"))?.focus({ preventScroll: true });
        }
    }

    async function refresh() {
        if (refreshing) return;
        refreshing = true;
        loading.textContent = "Обновление данных…";
        const controller = new AbortController();
        const deadline = window.setTimeout(() => controller.abort(), interval - 1000);
        try {
            const response = await fetch(page.dataset.crmRefresh, {
                cache: "no-store",
                redirect: "error",
                signal: controller.signal,
            });
            if (!response.ok) throw new Error("CRM refresh failed");
            const next = new DOMParser().parseFromString(await response.text(), "text/html")
                .querySelector("[data-crm-refresh]");
            if (next?.dataset.crmRefresh !== page.dataset.crmRefresh) {
                throw new Error("Unexpected CRM refresh page");
            }
            updateRegions(next);
            status.textContent = "";
        } catch {
            status.textContent = "Не удалось обновить данные. Показаны последние загруженные данные. Повтор произойдёт автоматически.";
        } finally {
            window.clearTimeout(deadline);
            loading.textContent = "";
            refreshing = false;
        }
    }

    window.setInterval(refresh, interval);
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden) refresh();
    });
})();
