const test = require("node:test");
const assert = require("node:assert/strict");
const {modalPointInsideImage, modalImageTapCloses, forgePageTarget} = require("../javascript/imageviewer.js");

test("touch blank letterboxing dismisses landscape and portrait images", () => {
    const rect = {left:10,top:20,width:400,height:800};
    assert.equal(modalPointInsideImage(rect,1024,512,210,420),true);
    assert.equal(modalPointInsideImage(rect,1024,512,210,100),false);
    assert.equal(modalImageTapCloses(rect,1024,512,210,100,true,true,false),true);
    assert.equal(modalImageTapCloses(rect,1024,512,210,420,true,true,false),false);
    const landscape = {left:0,top:0,width:1200,height:600};
    assert.equal(modalImageTapCloses(landscape,512,1024,100,300,true,true,false),true);
    assert.equal(modalImageTapCloses(landscape,512,1024,600,300,true,true,false),false);
});

test("mouse dismissal is preserved; gesture-generated clicks never dismiss", () => {
    const rect = {left:0,top:0,width:400,height:800};
    assert.equal(modalImageTapCloses(rect,1024,512,200,400,true,false,false),true);
    assert.equal(modalImageTapCloses(rect,1024,512,200,100,true,true,true),false);
    assert.equal(modalImageTapCloses(rect,1024,512,200,400,true,false,true),false);
    assert.equal(modalImageTapCloses(rect,1024,512,200,100,false,true,false),false);
});

test("lightbox crosses page boundaries, including one-image pages", () => {
    assert.equal(forgePageTarget(0, 3, 11, 12, 1), 1);
    assert.equal(forgePageTarget(1, 3, 0, 12, -1), 0);
    assert.equal(forgePageTarget(2, 3, 0, 1, 1), 0);
    assert.equal(forgePageTarget(0, 3, 0, 1, -1), 2);
    assert.equal(forgePageTarget(1, 3, 4, 12, 1), null);
    assert.equal(forgePageTarget(0, 1, 0, 1, 1), null);
});
