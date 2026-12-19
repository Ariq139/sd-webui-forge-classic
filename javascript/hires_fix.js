function onCalcResolutionHires(enable, width, height, hr_scale, hr_resize_x, hr_resize_y) {
    const root = gradioApp();
    const legacy = getUIOption("use_old_hires_fix_width_height", false);
    const setInactive = (elem, inactive) => elem?.classList?.toggle("inactive", !!inactive);

    const row = root.getElementById("txt2img_hires_fix_row2");
    if (row) row.style.display = legacy ? "none" : "";

    // Gradio can remount Hires. fix controls while applying a preset, or
    // hide the tab entirely. The _js callback must still return its inputs
    // rather than failing and making slider/Generate actions unresponsive.
    setInactive(root.getElementById("txt2img_hr_scale"), legacy || hr_resize_x > 0 || hr_resize_y > 0);
    setInactive(root.getElementById("txt2img_hr_resize_x"), legacy || hr_resize_x == 0);
    setInactive(root.getElementById("txt2img_hr_resize_y"), legacy || hr_resize_y == 0);

    return [enable, width, height, hr_scale, hr_resize_x, hr_resize_y];
}
