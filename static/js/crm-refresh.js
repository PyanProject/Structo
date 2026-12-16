(() => {
    const page = document.querySelector("[data-crm-refresh]");
    const navigation = document.querySelector("[data-notifications-url]");
    if (!page && !navigation) return;

    const interval = Number(page?.dataset.refreshInterval ?? navigation.dataset.notificationsInterval) * 1000;
    const status = page?.querySelector("[data-refresh-error]");
    const loading = page?.querySelector("[data-refresh-loading]");
    const regions = [...(page?.querySelectorAll("[data-refresh-region]") ?? [])];
    const badges = [...(navigation?.querySelectorAll("[data-notification-count]") ?? [])];
    const ticketRows = [...document.querySelectorAll("tr[data-ticket-id]")];
    const ticket = document.querySelector("[data-ticket-read-url]");
    let readConfirmed = !ticket;
    let updatingBadges = false;
    let refreshing = false;

    async function refreshBadges() {
        if (!navigation || updatingBadges) return;
        updatingBadges = true;
        try {
            const options = { cache: "no-store", redirect: "error" };
            const timeout = () => AbortSignal.timeout(interval - 1000);
            if (!readConfirmed) {
                try {
                    const csrf = navigation.querySelector("[data-crm-logout]").elements.csrf_token.value;
                    const read = await fetch(ticket.dataset.ticketReadUrl, {
                        ...options, signal: timeout(), method: "POST",
                        headers: { "X-CSRF-Token": csrf },
                        body: new URLSearchParams({ message_id: ticket.dataset.messageId }),
                    });
                    readConfirmed = read.status === 204;
                } catch {
                    // Retry the read confirmation on the next poll and fetch counts now.
                }
            }
            const url = new URL(navigation.dataset.notificationsUrl, location.href);
            for (const row of ticketRows) url.searchParams.append("ticket_id", row.dataset.ticketId);
            const response = await fetch(url, { ...options, signal: timeout() });
            if (!response.ok) return;
            const counts = await response.json();
            if (!counts || badges.some(badge => {
                const count = counts[badge.dataset.notificationCount];
                return !Number.isSafeInteger(count) || count < 0;
            })) return;
            if (ticketRows.length) {
                if (!Array.isArray(counts.unread_ticket_ids)) return;
                const unread = new Set(counts.unread_ticket_ids);
                for (const row of ticketRows) {
                    const highlighted = unread.has(Number(row.dataset.ticketId));
                    row.classList.toggle("ticket-unread", highlighted);
                    row.querySelector(".ticket-unread-dot").hidden = !highlighted;
                }
            }
            for (const badge of badges) {
                const count = counts[badge.dataset.notificationCount];
                badge.textContent = String(count);
                badge.hidden = count === 0;
            }
        } catch {
            // The next poll retries; retain the last successfully loaded counts.
        } finally {
            updatingBadges = false;
        }
    }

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

    async function refreshPage() {
        if (!page || refreshing) return;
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

    function refresh() {
        if (document.hidden) return;
        refreshBadges();
        refreshPage();
    }

    window.setInterval(refresh, interval);
    document.addEventListener("visibilitychange", refresh);
    if (!document.hidden) refreshBadges();
})();
