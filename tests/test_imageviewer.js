const test = require("node:test");
const assert = require("node:assert/strict");
const {modalPointInsideImage, modalImageTapCloses, forgePageTarget, modalZoomGeometry, modalClampZoom, modalFocalZoom, modalGestureScale} = require("../javascript/imageviewer.js");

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


test("pointer anchored zoom keeps the same image pixel under the pointer", () => {
    const g = modalZoomGeometry({width:400,height:400},1024,1024);
    const start = {scale:1,x:0,y:0,native:false};
    const point = {x:120,y:-80};
    const next = modalFocalZoom(start,2,point,point,g);
    assert.equal(next.scale,2);
    assert.equal(next.x,-120);
    assert.equal(next.y,80);
    assert.equal((point.x-next.x)/next.scale,point.x);
    assert.equal((point.y-next.y)/next.scale,point.y);
});

test("pinch can move its midpoint while zooming and pan stays within image bounds", () => {
    const g = modalZoomGeometry({width:400,height:800},1024,512);
    const start = {scale:1,x:0,y:0,native:false};
    const next = modalFocalZoom(start,5,{x:70,y:20},{x:90,y:40},g);
    assert.equal(next.x,-260);
    assert.equal(next.y,-60);
    const clamped = modalClampZoom({...next,x:9999,y:-9999},g);
    assert.equal(clamped.x,800);
    assert.equal(clamped.y,-100);
    const fit = modalFocalZoom(clamped,1,{x:90,y:40},{x:90,y:40},g);
    assert.equal(fit.x,0);
    assert.equal(fit.y,0);
    assert.equal(modalZoomGeometry({width:0,height:800},1024,512),null);
});


test("wheel and pinch scaling respect small native originals without snapping to fit", () => {
    const g=modalZoomGeometry({width:400,height:800},100,100);
    assert.equal(g.nativeScale,.25);
    assert.equal(modalGestureScale(.2,g),.25);
    assert.equal(modalGestureScale(.5,g),.5);
    assert.equal(modalGestureScale(20,g),12);
    const large=modalZoomGeometry({width:400,height:800},1024,1024);
    assert.equal(modalGestureScale(.8,large),1);
});
