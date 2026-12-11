// One gate for every DOM write caused by a remote response. Advance it
// synchronously on the user gesture, before the network request can settle.
const root = element.querySelector(".dbv2");
if (!root || root.dataset.bound) return;
root.dataset.bound = "true";

const byRole = name => root.querySelector('[data-role="' + name + '"]');
const activeStatuses = new Set(["pending", "running"]);
const pending = new Set();
const latest = {comparison: 0, assistant: 0, explain: 0};
const base = new URL("v2/ui/", window.location.href);
const modes = [...root.querySelectorAll('input[name="dbv2-mode"]')];
const picker = byRole("file");
const question = byRole("question");

let token;
let opening;
let epoch = 0;
let serial = 0;
let selected = false;
let selecting = false;
let hasDecision = false;
let pollTimer = null;
let polling = false;
let disposed = false;

function node(tag, content, className) {
    const item = document.createElement(tag);
    if (content !== undefined && content !== null) item.textContent = String(content);
    if (className) item.className = className;
    return item;
}

function showText(role, text) {
    byRole(role).textContent = text || "";
}

function displayImage(role, data) {
    const image = byRole(role);
    const allowed = typeof data === "string" && /^data:image\/(?:jpeg|png);base64,/.test(data);
    if (allowed) image.src = data;
    else image.removeAttribute("src");
    image.hidden = !allowed;
}

function status(lane, label, state) {
    const item = byRole(lane + "-status");
    item.textContent = label;
    item.dataset.state = state || "disabled";
}

function updateControls() {
    for (const role of ["predict", "comparison", "observe"]) byRole(role).disabled = !selected || selecting;
    byRole("ask").disabled = !selected || selecting || !question.value.trim();
    byRole("explain").disabled = !hasDecision || selecting;
    modes.forEach(mode => { mode.disabled = selecting; });
}

async function openSession() {
    const response = await fetch(new URL("session", base), {method: "POST", cache: "no-store", redirect: "error"});
    if (!response.ok) throw new Error("Không mở được phiên.");
    token = (await response.json()).token;
    return token;
}

function sessionToken() {
    if (!opening) opening = openSession().catch(error => { opening = null; throw error; });
    return opening;
}

async function call(path, {method = "GET", body, signal} = {}) {
    const ownToken = await sessionToken();
    if (disposed) return null;
    const headers = {"X-DogBreed-Session": ownToken};
    if (typeof body === "string") headers["Content-Type"] = "application/json";
    const response = await fetch(new URL(path, base), {
        method, headers, body, signal, cache: "no-store", redirect: "error",
    });
    if (response.status === 409) return null;
    if (!response.ok) {
        const failure = await response.json().catch(() => ({}));
        const state = response.status === 504 ? "timeout" : "unavailable";
        const message = typeof failure.error === "string" && typeof failure.detail === "string"
            ? failure.detail
            : response.status === 404 ? "Phiên đã kết thúc. Vui lòng tải lại trang."
            : "Không thực hiện được yêu cầu. Vui lòng thử lại.";
        throw Object.assign(new Error(message), {state});
    }
    return response.json();
}

function action(name, fields) {
    return call("action", {method: "POST", body: JSON.stringify({name, ...fields})});
}

function current(expected, lane, sequence) {
    return !disposed && root.isConnected && expected === epoch &&
        (lane === undefined || latest[lane] === sequence);
}

function apply(data, expected, lane, sequence) {
    return data && data.epoch === expected && current(expected, lane, sequence);
}

function resetCnn(message) {
    status("cnn", message);
    byRole("cnn-summary").replaceChildren();
    byRole("cnn-top5").replaceChildren();
    showText("explain-notice", "");
    displayImage("overlay", null);
    hasDecision = false;
}

function resetLane(lane) {
    byRole(lane + "-panel").replaceChildren();
    status(lane, "Chưa chạy");
}

function advance(message) {
    epoch += 1;
    pending.clear();
    for (const lane of Object.keys(latest)) latest[lane] = 0;
    if (pollTimer !== null) clearTimeout(pollTimer);
    pollTimer = null;
    resetCnn(message);
    resetLane("comparison");
    resetLane("assistant");
    return epoch;
}

function selectedMode() {
    return modes.find(mode => mode.checked).value;
}

function renderPreview(data) {
    selected = Boolean(data.selected);
    displayImage("original", data.original);
    displayImage("preprocessed", data.preprocessed);
    showText("upload-notice", data.notice);
    status("cnn", selected ? "Ảnh sẵn sàng. Nhấn Phân loại." : "Tải ảnh lên rồi nhấn Phân loại.");
}

async function changeSelection(file, clear = false) {
    const tooLarge = file && file.size > 10 * 1024 * 1024;
    if (clear) {
        picker.value = "";
        question.value = "";
        modes[0].checked = true;
    }
    showText("filename", file ? file.name : "Chưa chọn tệp");
    const expected = advance("Đang cập nhật ảnh…");
    selected = false;
    selecting = true;
    displayImage("original", null);
    displayImage("preprocessed", null);
    showText("upload-notice", tooLarge ? "Ảnh vượt giới hạn 10 MB." : "");
    updateControls();
    try {
        const data = await call("photo?epoch=" + expected + "&mode=" + selectedMode(), {
            method: "PUT", body: tooLarge ? null : file,
        });
        if (apply(data, expected)) {
            renderPreview(data);
            if (tooLarge) showText("upload-notice", "Ảnh vượt giới hạn 10 MB. Vui lòng chọn ảnh nhỏ hơn.");
            else if (file && file.size === 0) showText("upload-notice", "Tệp ảnh trống.");
        }
    } catch (error) {
        if (current(expected)) showText("upload-notice", error.message);
    } finally {
        if (current(expected)) {
            selecting = false;
            updateControls();
        }
    }
}

async function changeMode() {
    const expected = advance("Đang cập nhật chế độ…");
    selecting = true;
    displayImage("preprocessed", null);
    updateControls();
    try {
        const data = await action("mode", {epoch: expected, mode: selectedMode()});
        if (apply(data, expected)) renderPreview(data);
    } catch (error) {
        if (current(expected)) showText("upload-notice", error.message);
    } finally {
        if (current(expected)) {
            selecting = false;
            updateControls();
        }
    }
}

function rankRows(list, items, format, probability = false) {
    list.replaceChildren(...items.map(([name, score]) => {
        const line = node("li");
        line.append(node("span", name), node("strong", format(score)));
        if (probability) {
            const gauge = node("progress");
            gauge.max = 1;
            gauge.value = score;
            gauge.setAttribute("aria-label", name);
            line.append(gauge);
        }
        return line;
    }));
}

function renderCnn(data) {
    status("cnn", data.status);
    const summary = byRole("cnn-summary");
    if (data.breed) summary.append(node("h3", data.breed));
    if (data.confidence) summary.append(node("p", "Độ tin cậy đã hiệu chỉnh · " + data.confidence, "dbv2-metric"));
    if (data.latency) summary.append(node("p", "Thời gian mô hình · " + data.latency, "dbv2-metric"));
    rankRows(byRole("cnn-top5"), data.top5, value => (value * 100).toFixed(2) + "%", true);
    hasDecision = Boolean(data.breed);
    updateControls();
}

async function predict() {
    const expected = advance("CNN đang xử lý…");
    updateControls();
    try {
        const data = await action("predict", {epoch: expected});
        if (apply(data, expected)) {
            if (data.cnn) renderCnn(data.cnn);
            else status("cnn", data.notice, "error");
        }
    } catch (error) {
        if (current(expected)) status("cnn", error.message, "error");
    }
}

async function explain() {
    const expected = epoch;
    const sequence = latest.explain = ++serial;
    displayImage("overlay", null);
    showText("explain-notice", "Đang tạo Grad-CAM…");
    try {
        const data = await action("explain", {epoch: expected, sequence});
        if (apply(data, expected, "explain", sequence)) {
            displayImage("overlay", data.overlay);
            showText("explain-notice", data.notice || "Vùng ảnh ảnh hưởng đến dự đoán CNN.");
        }
    } catch (error) {
        if (current(expected, "explain", sequence)) showText("explain-notice", error.message);
    }
}

function appendSource(list, source) {
    if (typeof source.url !== "string" || !/^https?:\/\//i.test(source.url)) return;
    const link = node("a", source.title);
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const item = node("li");
    item.append(link);
    list.append(item);
}

function branchPanel(lane, data) {
    status(lane, data.label, data.status);
    const panel = byRole(lane + "-panel");
    panel.replaceChildren();
    if (data.profile) panel.append(node("p", "Profile · " + data.profile, "dbv2-metric"));
    if (data.notice) panel.append(node("p", data.notice, "dbv2-notice"));
    if (data.latency_ms != null) panel.append(node("p", "Thời gian mô hình · " + data.latency_ms.toFixed(1) + " ms", "dbv2-metric"));
    if (lane === "comparison") {
        if (data.top5 && data.top5.length) {
            panel.append(node("h3", "Top-1 · " + data.top5[0][0]));
            if (data.assessment) panel.append(node("p", data.assessment));
            const ranks = node("ol", null, "dbv2-rank");
            ranks.setAttribute("aria-label", "Top 5 SigLIP 2");
            panel.append(node("p", "Top 5 · Logit chưa hiệu chuẩn", "dbv2-metric"), ranks);
            rankRows(ranks, data.top5, score => score.toFixed(3));
        }
        return;
    }
    if (data.retrieval) panel.append(node("p", "KB · " + data.retrieval, "dbv2-metric"));
    if (data.uncertainty) panel.append(node("p", "Mức bất định · " + data.uncertainty, "dbv2-metric"));
    if (data.attributes && data.attributes.length) {
        const items = node("ul");
        data.attributes.forEach(([label, value]) => items.append(node("li", label + " · " + value)));
        panel.append(node("h3", "Đặc điểm quan sát"), items);
    }
    if (data.answer) panel.append(node("p", data.answer, "dbv2-answer"));
    if (data.abstention) panel.append(node("p", "Từ chối trả lời · " + data.abstention, "dbv2-notice"));
    if (data.sources && data.sources.length) {
        const sources = node("ul");
        data.sources.forEach(source => appendSource(sources, source));
        if (sources.childElementCount) panel.append(node("h3", "Nguồn đã dẫn"), sources);
    }
}

function schedulePoll(delay) {
    if (pollTimer !== null || polling || !pending.size || disposed || document.hidden) return;
    pollTimer = setTimeout(poll, delay);
}

async function poll() {
    pollTimer = null;
    if (!pending.size || disposed || document.hidden) return;
    polling = true;
    const expected = epoch;
    try {
        const data = await call("status?epoch=" + expected, {signal: AbortSignal.timeout(6000)});
        if (!apply(data, expected)) return;
        for (const lane of pending) {
            const result = data[lane];
            if (result.sequence !== latest[lane]) continue;
            branchPanel(lane, result);
            if (!activeStatuses.has(result.status)) pending.delete(lane);
        }
    } catch (error) {
        if (current(expected) && error.name !== "TimeoutError") {
            for (const lane of pending) status(lane, error.message, error.state || "unavailable");
            pending.clear();
        }
    } finally {
        polling = false;
        schedulePoll(800);
    }
}

async function submit(name) {
    const expected = epoch;
    const lane = name === "comparison" ? name : "assistant";
    const sequence = latest[lane] = ++serial;
    pending.add(lane);
    byRole(lane + "-panel").replaceChildren();
    status(lane, "Đang gửi yêu cầu…", "pending");
    const fields = {epoch: expected, sequence};
    if (name === "assistant") fields.question = question.value;
    try {
        const data = await action(name, fields);
        if (apply(data, expected, lane, sequence)) schedulePoll(0);
    } catch (error) {
        if (current(expected, lane, sequence)) {
            pending.delete(lane);
            status(lane, error.message, error.state || "unavailable");
        }
    }
}

picker.addEventListener("change", () => changeSelection(picker.files[0] || null));
modes.forEach(mode => mode.addEventListener("change", changeMode));
question.addEventListener("input", updateControls);
byRole("clear").addEventListener("click", () => changeSelection(null, true));
byRole("predict").addEventListener("click", predict);
byRole("explain").addEventListener("click", explain);
byRole("comparison").addEventListener("click", () => submit("comparison"));
byRole("ask").addEventListener("click", () => submit("assistant"));
byRole("observe").addEventListener("click", () => submit("observe"));
root.querySelectorAll("[data-question]").forEach(button => button.addEventListener("click", () => {
    question.value = button.dataset.question;
    question.focus();
    updateControls();
}));
document.addEventListener("visibilitychange", () => schedulePoll(0));
window.addEventListener("pagehide", event => {
    if (disposed || event.persisted) return;
    disposed = true;
    pending.clear();
    clearTimeout(pollTimer);
    if (token) void fetch(new URL("session", base), {
        method: "DELETE", headers: {"X-DogBreed-Session": token}, keepalive: true,
    }).catch(() => {});
});
updateControls();
