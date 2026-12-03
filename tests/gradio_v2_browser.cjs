const assert = require("node:assert/strict");
const { chromium } = require(process.env.DOGBREED_PLAYWRIGHT_MODULE);

const [url, image] = process.argv.slice(2);
const gate = () => {
    let resolve;
    const promise = new Promise(done => { resolve = done; });
    return { promise, resolve };
};

(async () => {
    const browser = await chromium.launch({
        headless: true, executablePath: process.env.DOGBREED_BROWSER || undefined,
    });
    try {
        const page = await browser.newPage({ viewport: { width: 1280, height: 970 } });
        const external = [];
        const errors = [];
        const uiResponses = [];
        page.on("response", response => { if (response.url().includes("/v2/ui/")) uiResponses.push([response.url(), response.status()]); });
        page.on("pageerror", error => errors.push(error.message));
        page.on("console", message => {
            if (message.type() === "error" && message.text().includes("js_on_load")) errors.push(message.text());
        });
        await page.route("**/*", async route => {
            if (route.request().url().startsWith(url)) return route.continue();
            external.push(route.request().url());
            return route.abort();
        });
        await page.goto(url);
        const role = name => page.locator('[data-role="' + name + '"]');
        const selection = async () => {
            await role("file").setInputFiles(image);
            try {
                await page.waitForFunction(() => !document.querySelector('[data-role="predict"]').disabled, null, {timeout: 8000});
            } catch (error) {
                const notice = await role("upload-notice").textContent();
                const bound = await page.locator(".dbv2").getAttribute("data-bound");
                throw new Error(JSON.stringify({notice, bound, errors, external, uiResponses}), {cause: error});
            }
        };
        await page.getByRole("heading", { name: "DogBreedID V2" }).waitFor();
        await selection();
        await role("predict").click();
        await page.getByRole("heading", { name: "Golden Retriever" }).waitFor();
        await role("explain").click();
        await role("overlay").waitFor({ state: "visible" });
        await role("comparison").click();
        await page.getByRole("heading", { name: "Top-1 · Malamute" }).waitFor();
        await role("question").fill("Siberian Husky có đặc điểm gì?");
        await role("ask").click();
        await page.getByRole("heading", { name: "Nguồn đã dẫn" }).waitFor();
        if (process.env.DOGBREED_UI_SCREENSHOT) {
            await page.screenshot({ path: process.env.DOGBREED_UI_SCREENSHOT, fullPage: true });
        }

        // Response has passed all server-side guards and is delayed just
        // before delivery. Clearing must still defeat the stale DOM write.
        const cnnArrived = gate(), deliverCnn = gate();
        await page.route("**/v2/ui/action", async route => {
            const body = route.request().postDataJSON();
            if (body.name !== "predict") return route.continue();
            const response = await route.fetch();
            const data = await response.json();
            assert.equal(data.cnn.breed, "Golden Retriever");
            cnnArrived.resolve();
            await deliverCnn.promise;
            await route.fulfill({ response });
        }, { times: 1 });
        await role("predict").click();
        await cnnArrived.promise;
        await role("clear").click();
        await page.getByText("Tải ảnh lên rồi nhấn Phân loại.", { exact: true }).waitFor();
        deliverCnn.resolve();
        await page.waitForTimeout(150);
        assert.equal(await role("cnn-summary").textContent(), "");
        assert.equal(await role("overlay").isVisible(), false);

        await selection();
        await role("predict").click();
        await page.getByRole("heading", { name: "Golden Retriever" }).waitFor();

        // Hold an already-successful old poll response across a Clear, then
        // allow it to reach the browser after the new empty selection.
        const pollArrived = gate(), deliverPoll = gate();
        let held = false;
        await page.route("**/v2/ui/status?*", async route => {
            const response = await route.fetch();
            const data = await response.json();
            if (!held && data.comparison?.status === "ok") {
                held = true;
                pollArrived.resolve();
                await deliverPoll.promise;
            }
            await route.fulfill({ response });
        });
        await role("comparison").click();
        await pollArrived.promise;
        await role("clear").click();
        await page.getByText("Tải ảnh lên rồi nhấn Phân loại.", { exact: true }).waitFor();
        deliverPoll.resolve();
        await page.waitForTimeout(950);
        assert.equal(await role("comparison-panel").textContent(), "");
        assert.equal(await role("comparison-status").textContent(), "Chưa chạy");
        assert.equal(await role("original").isVisible(), false);

        // A later question wins even if the previous poll is already in
        // flight. The independent Comparison panel remains intact.
        await page.unroute("**/v2/ui/status?*");
        await selection();
        await role("predict").click();
        await page.getByRole("heading", { name: "Golden Retriever" }).waitFor();
        await role("comparison").click();
        await page.getByRole("heading", { name: "Top-1 · Malamute" }).waitFor();
        const assistantArrived = gate(), deliverAssistant = gate();
        let assistantHeld = false;
        await page.route("**/v2/ui/status?*", async route => {
            const response = await route.fetch();
            const data = await response.json();
            if (!assistantHeld && data.assistant?.status === "ok") {
                assistantHeld = true;
                assistantArrived.resolve();
                await deliverAssistant.promise;
            }
            await route.fulfill({ response });
        });
        await role("question").fill("Siberian Husky có đặc điểm gì?");
        await role("ask").click();
        await assistantArrived.promise;
        await role("question").fill("Tra cứu giống Poodle");
        const accepted = page.waitForResponse(response =>
            response.url().endsWith("/v2/ui/action") && response.request().postData()?.includes("Poodle")
        );
        await role("ask").click();
        assert.equal((await accepted).ok(), true);
        deliverAssistant.resolve();
        await role("assistant-panel").getByText("KB · Tên giống chưa rõ", { exact: true }).waitFor();
        assert.equal(await role("assistant-panel").getByRole("heading", { name: "Nguồn đã dẫn" }).count(), 0);
        assert.equal(await page.getByRole("heading", { name: "Top-1 · Malamute" }).count(), 1);

        const second = await browser.newPage({ viewport: { width: 390, height: 850 } });
        await second.goto(url);
        await second.getByRole("heading", { name: "DogBreedID V2" }).waitFor();
        assert.equal(await second.locator('[data-role="predict"]').isDisabled(), true);
        assert.equal(await second.locator('[data-role="cnn-summary"]').textContent(), "");
        const widths = await second.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
        assert.ok(widths[0] <= widths[1] + 2, "mobile page overflows");
        assert.deepEqual(errors, []);
        assert.deepEqual(external, []);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
