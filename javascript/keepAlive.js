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
            const ch = new MessageChannel();
            ch.port1.onmessage = () => {
                if (!bgPending.delete(id)) return;
                ch.port1.close();
                ch.port2.close();
                cb(performance.now());
            };
            bgPending.set(id, ch);
            ch.port2.postMessage(null);
            return id;
        };

        window.cancelAnimationFrame = function (id) {
            const ch = bgPending.get(id);
            if (!ch) { if (id >= 0) _caf(id); return; }
            bgPending.delete(id);
            ch.port1.close();
            ch.port2.close();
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
