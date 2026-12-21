const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const uiSource = fs.readFileSync(path.join(__dirname, "../javascript/ui.js"), "utf8");

function section(start, end) {
    const from = uiSource.indexOf(start);
    const to = uiSource.indexOf(end, from);
    assert.ok(from >= 0 && to > from, "Could not locate gallery mode functions");
    return uiSource.slice(from, to);
}

test("Haoming mode leaves the native main gallery alone; Forge mode enables both projections", () => {
    const options = {};
    const getUIOption = (key, fallback) => options[key] ?? fallback;
    const controllers = {
        txt2img: {record: {token:"task", delivered:false, recover:false}, env:{hasReceipt:() => false}},
        img2img: {record: {token:"task", delivered:false, recover:false}, env:{hasReceipt:() => false}},
    };
    const modeFunctions = new Function("getUIOption", "generationRecovery",
        section("function forgeLiveResultsMode()", "function forgeNativeGalleryDelivered(") +
        "\nreturn {forgeLiveResultsMode, forgePrimaryLiveWanted};"
    )(getUIOption, controllers);

    class FakeCompletedGallery {
        constructor(tab, env) { this.tab = tab; this.env = env; }
    }
    const factory = new Function("ForgeCompletedGallery", "completedGalleries",
        "forgeLiveResultsMode", "forgePrimaryLiveWanted", "forgeNativeGalleryDelivered",
        "getUIOption", "gradioApp", "forgeDispatchCompletedAction", "forgeWorkspaceStore",
        section("function completedGallery(tab)", "function recoveryController(tab)") +
        "\nreturn completedGallery;"
    )(FakeCompletedGallery, {}, modeFunctions.forgeLiveResultsMode,
        modeFunctions.forgePrimaryLiveWanted, () => false,
        getUIOption, () => ({}), () => true, () => ({}));

    const galleries = ["txt2img", "img2img"].map(factory);
    // The default setting and explicit Haoming choice do not overlay the
    // native preview/gallery, and do not reveal a second results gallery.
    for (const gallery of galleries) {
        assert.equal(gallery.env.enabled(), false);
        assert.equal(gallery.env.secondary(), false);
        assert.equal(gallery.env.primary(gallery.tab, "task"), false);
    }
    options.forge_live_gallery_mode = "forge";
    for (const gallery of galleries) {
        assert.equal(gallery.env.enabled(), true);
        assert.equal(gallery.env.secondary(), true);
        assert.equal(gallery.env.primary(gallery.tab, "task"), true);
    }
    // Native delivery should replace the *main* Forge live panel; the second
    // completed-image gallery remains available for the finished task.
    controllers.txt2img.record.delivered = true;
    assert.equal(galleries[0].env.primary("txt2img", "task"), false);
    assert.equal(galleries[0].env.secondary(), true);
    options.forge_live_gallery_mode = "haoming";
    for (const gallery of galleries) assert.equal(gallery.env.enabled(), false);
    // A backgrounded Haoming job recovers retained results in the main
    // gallery only; the second disclosure remains hidden.
    controllers.img2img.record.recover = true;
    assert.equal(galleries[1].env.enabled(), true);
    assert.equal(galleries[1].env.primary("img2img", "task"), true);
    assert.equal(galleries[1].env.primary("img2img", "old-task"), false);
    assert.equal(galleries[1].env.secondary(), false);
    controllers.img2img.record.delivered = true;
    controllers.img2img.record.recover = false;
    assert.equal(galleries[1].env.enabled(), false);
});

test("Do not show images setting still suppresses Forge completed panels", () => {
    const options = {forge_live_gallery_mode:"forge", do_not_show_images:true};
    const getUIOption = (name, fallback) => options[name] ?? fallback;
    const api = new Function("getUIOption", "generationRecovery",
        section("function forgeLiveResultsMode()", "function forgeNativeGalleryDelivered(") +
        "\nreturn {forgePrimaryLiveWanted};"
    )(getUIOption, {txt2img:{record:{token:"task", delivered:false}}});
    assert.equal(api.forgePrimaryLiveWanted("txt2img", "task"), false);
});
