// https://github.com/Haoming02/sd-webui-forge-classic/issues/1051#issuecomment-4414473943

(function () {
    function keepAlive() {
        const _raf = window.requestAnimationFrame.bind(window);
        const _caf = window.cancelAnimationFrame.bind(window);
        const bgPending = new Map();
        let bgId = -1;

        window.requestAnimationFrame = function (cb) {
            if (!document.hidden) return _raf(cb);
            const id = bgId--;
            const timer = setTimeout(() => {
                if (!bgPending.delete(id)) return;
                cb(performance.now());
            }, 16);
            bgPending.set(id, timer);
            return id;
        };

        window.cancelAnimationFrame = function (id) {
            if (!bgPending.has(id)) { if (id >= 0) _caf(id); return; }
            clearTimeout(bgPending.get(id));
            bgPending.delete(id);
        };
    }

    let installed = false;
    onOptionsAvailable(() => {
        if (opts.keep_alive && !installed && !window.matchMedia("(pointer: coarse), (max-width: 700px)").matches) {
            installed = true;
            keepAlive();
        }
    });
})();
