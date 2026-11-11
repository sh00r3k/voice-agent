// Operator console front end. Every value from the API is rendered with textContent.

const root = document.getElementById("root");
let session = null;
let locationId = "";

const ERRORS = {
  invalid_credentials: "Неверная почта или пароль.",
  forbidden: "Нет доступа к этому разделу.",
  reason_required: "Укажите причину просмотра.",
  reconciliation_unknown: "Исход записи неизвестен, идёт сверка с системой записи.",
  reconciliation_pending: "Сверка с системой записи не завершена.",
  already_booked: "Сверка нашла запись в системе клиента.",
  closed: "Заявка уже закрыта.",
  invalid_number: "Введите номер в формате +79990000000.",
  transfer_target_is_forwarded_number:
    "Номер перевода совпадает с номером, который обслуживает бот: звонок вернётся к боту.",
  field_not_allowed: "Это поле нельзя менять в вашем пакете.",
  voice_settings_missing: "Филиал ещё не подключён: настройки звонков не созданы.",
  invalid_period: "Период указан неверно.",
  unavailable: "Сервис временно недоступен.",
};
const OUTCOMES = {
  booked: ["Записан", "tag-ok"],
  transferred: ["Передан человеку", "tag-info"],
  request: ["Заявка", "tag-warn"],
  abandoned: ["Сорвался", "tag-danger"],
  completed: ["Завершён", "tag-ok"],
  active: ["Идёт", "tag-info"],
};
const CODES = {
  caller_request: "Абонент попросил человека",
  provider_failure: "Сбой провайдера",
  no_capacity: "Нет свободных линий",
  database_unavailable: "Сбой базы данных",
  callback: "Перезвонить",
  after_hours: "Нерабочее время",
  no_answer: "Человек не ответил",
  busy: "Линия человека занята",
  booking_open: "Запись не удалась",
  booking_awaiting_reconcile: "Исход записи неизвестен",
  booking_closed: "Заявка закрыта",
};
const code = (value) => (value ? CODES[value] ?? value : "—");
const RECONCILIATION = {
  none: ["Запись не создавалась", "tag-plain"],
  unknown: ["Исход неизвестен", "tag-warn"],
  confirmed: ["Запись найдена", "tag-ok"],
  not_found: ["Запись не найдена", "tag-plain"],
  unresolved: ["Сверка без ответа, проверьте вручную", "tag-warn"],
};
const CHECKLIST = {
  number_assigned: "Номер подключён к боту",
  transfer_target_set: "Указан номер для перевода на человека",
  test_call_received: "Получен первый звонок через переадресацию",
};
const NAV = [
  { hash: "#/calls", label: "Звонки", permission: "calls" },
  { hash: "#/requests", label: "Заявки", permission: "requests" },
  { hash: "#/settings", label: "Настройки", permission: "settings" },
  { hash: "#/report", label: "Отчёт и минуты", permission: "usage" },
];

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (value === true) node.setAttribute(key, "");
    else if (value !== false && value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

class ApiError extends Error {
  constructor(status, code) {
    super(code);
    this.status = status;
    this.code = code;
  }
}

async function request(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "unavailable");
  }
  if (response.status === 401 && path !== "/api/login") {
    session = null;
    renderLogin();
    throw new ApiError(401, "unauthenticated");
  }
  if (!response.ok) {
    let code = "unavailable";
    try {
      const detail = (await response.json()).detail;
      if (typeof detail === "string") code = detail;
    } catch {
      // A non-JSON error body keeps the generic message.
    }
    throw new ApiError(response.status, code);
  }
  return response;
}

const getJson = async (path) => (await request("GET", path)).json();
const message = (error) => ERRORS[error.code] ?? "Не удалось выполнить действие. Повторите попытку.";
const dateFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", timeZone: "Europe/Moscow",
});
const when = (iso) => (iso ? dateFormat.format(new Date(iso)) : "—");
const tag = ([text, kind]) => h("span", { class: `tag ${kind}` }, text);
const locationName = (id) => session.locations.find((item) => item.id === id)?.name ?? "—";
const withLocation = (path) =>
  locationId ? `${path}${path.includes("?") ? "&" : "?"}location_id=${locationId}` : path;

function skeleton() {
  return h("div", { class: "skeleton", "aria-busy": "true", "aria-label": "Загрузка" },
    h("div"), h("div"), h("div"), h("div"), h("div"));
}

function stateBlock(title, text, action) {
  return h("div", { class: "state" }, h("h2", {}, title), h("p", { class: "hint" }, text), action ?? null);
}

// Runs one screen through its four states: loading, error, empty, populated.
async function load(container, fetcher, render, empty) {
  container.replaceChildren(skeleton());
  try {
    const data = await fetcher();
    if (empty && empty.when(data)) {
      container.replaceChildren(stateBlock(empty.title, empty.text, empty.action ? empty.action() : null));
    } else {
      container.replaceChildren(render(data));
    }
  } catch (error) {
    if (error.status === 401) return;
    container.replaceChildren(
      stateBlock("Не удалось загрузить", message(error),
        h("button", { class: "btn", onclick: () => load(container, fetcher, render, empty) }, "Повторить")),
    );
  }
}

function page(title, tools, body) {
  return h("div", { class: "main" }, h("div", { class: "head" }, h("h1", {}, title), tools ?? null), body);
}

function locationPicker(onchange) {
  if (session.locations.length < 2) return null;
  return h("label", { class: "field" },
    h("span", {}, "Филиал"),
    h("select", {
      onchange: (event) => { locationId = event.target.value; onchange(); },
    },
    h("option", { value: "", selected: locationId === "" }, "Все"),
    session.locations.map((item) => h("option", { value: item.id, selected: locationId === item.id }, item.name))),
  );
}

function callsView() {
  const body = h("div");
  const refresh = () => load(body, () => getJson(withLocation("/api/calls")), renderCalls, {
    when: (data) => data.items.length === 0,
    title: "Звонков пока нет",
    text: "Звонки появятся здесь после подключения номера и первой переадресации.",
    action: () => (session.permissions.includes("settings")
      ? h("a", { class: "btn", href: "#/settings" }, "Открыть подключение") : null),
  });
  const view = page("Звонки", locationPicker(refresh), body);
  refresh();
  return view;
}

function renderCalls(data) {
  const rows = data.items.map((call) =>
    h("tr", { "data-link": "1", onclick: () => { location.hash = `#/calls/${call.id}`; } },
      h("td", { class: "num" }, when(call.started_at)),
      h("td", {}, locationName(call.location_id)),
      h("td", { class: "num" }, call.caller),
      h("td", {}, tag(OUTCOMES[call.outcome] ?? [call.outcome, "tag-plain"])),
      h("td", {}, code(call.transfer_summary))));
  return h("div", { class: "scroll" }, h("table", { class: "ledger" },
    h("thead", {}, h("tr", {}, ["Время", "Филиал", "Абонент", "Итог", "Сводка"].map((t) => h("th", {}, t)))),
    h("tbody", {}, rows)));
}

function callView(callId) {
  const body = h("div");
  load(body, () => getJson(`/api/calls/${callId}`), renderCall);
  return page("Звонок", h("a", { class: "btn", href: "#/calls" }, "К списку"), body);
}

function renderCall(call) {
  const output = h("div");
  const reason = h("input", { required: true, maxlength: "500", placeholder: "Например, разбор жалобы клиента" });
  const status = h("p", { class: "notice notice-error", role: "alert", hidden: true });
  const fail = (error) => { status.textContent = message(error); status.hidden = false; };

  async function showTranscript(event) {
    event.preventDefault();
    status.hidden = true;
    try {
      const response = await request("POST", `/api/calls/${call.id}/transcript`, { reason: reason.value });
      const { turns } = await response.json();
      output.replaceChildren(turns.length === 0
        ? stateBlock("Транскрипт пуст", "В разговоре нет распознанных реплик.")
        : h("div", { class: "turns" }, turns.map((turn) =>
            h("div", { class: "turn" }, h("b", {}, turn.speaker === "user" ? "абонент" : "бот"), h("span", {}, turn.text)))));
    } catch (error) { if (error.status !== 401) fail(error); }
  }

  async function playRecording() {
    status.hidden = true;
    try {
      const response = await request("POST", `/api/calls/${call.id}/recording`, { reason: reason.value });
      const url = URL.createObjectURL(await response.blob());
      output.replaceChildren(h("audio", { controls: true, src: url }));
    } catch (error) { if (error.status !== 401) fail(error); }
  }

  return h("div", { class: "detail" },
    h("dl", { class: "facts" },
      h("dt", {}, "Время"), h("dd", { class: "num" }, when(call.started_at)),
      h("dt", {}, "Филиал"), h("dd", {}, locationName(call.location_id)),
      h("dt", {}, "Абонент"), h("dd", { class: "num" }, call.caller),
      h("dt", {}, "Итог"), h("dd", {}, tag(OUTCOMES[call.outcome] ?? [call.outcome, "tag-plain"])),
      h("dt", {}, "Причина перевода"), h("dd", {}, code(call.transfer_summary))),
    h("form", { class: "form", onsubmit: showTranscript },
      h("label", { class: "field" }, h("span", {}, "Причина просмотра (попадёт в журнал доступа)"), reason),
      status,
      h("div", { class: "tools" },
        h("button", { class: "btn btn-primary", type: "submit" }, "Показать транскрипт"),
        call.has_recording ? h("button", { class: "btn", type: "button", onclick: playRecording }, "Прослушать запись") : null)),
    output);
}

function requestsView() {
  const body = h("div");
  const refresh = () => load(body, () => getJson(withLocation("/api/requests?status=open")),
    (data) => renderRequests(data, refresh), {
      when: (data) => data.items.length === 0,
      title: "Открытых заявок нет",
      text: "Заявки появляются, когда бот не смог завершить обращение сам.",
      action: () => h("a", { class: "btn", href: "#/calls" }, "Посмотреть звонки"),
    });
  const view = page("Заявки", locationPicker(refresh), body);
  refresh();
  return view;
}

function renderRequests(data, refresh) {
  const rows = data.items.map((item) => {
    const blocked = item.manual_booking_blocked;
    const failure = h("p", { class: "hint", role: "alert", hidden: true });
    async function book(event) {
      event.target.disabled = true;
      try {
        await request("POST", `/api/requests/${item.id}/manual-booking`);
        refresh();
      } catch (error) {
        event.target.disabled = false;
        if (error.status !== 401) { failure.textContent = message(error); failure.hidden = false; }
      }
    }
    return h("tr", {},
      h("td", { class: "num" }, when(item.created_at)),
      h("td", {}, locationName(item.location_id)),
      h("td", { class: "num" }, item.contact),
      h("td", {}, code(item.topic)),
      h("td", {}, code(item.reason)),
      h("td", {}, tag(RECONCILIATION[item.reconciliation] ?? ["Сверка", "tag-warn"])),
      h("td", {},
        h("button", { class: "btn", disabled: Boolean(blocked), onclick: book }, "Записать вручную"),
        blocked ? h("p", { class: "hint" }, ERRORS[blocked]) : null,
        failure));
  });
  return h("div", { class: "scroll" }, h("table", { class: "ledger" },
    h("thead", {}, h("tr", {}, ["Создана", "Филиал", "Контакт", "Тема", "Причина", "Сверка", "Действие"].map((t) => h("th", {}, t)))),
    h("tbody", {}, rows)));
}

function settingsView() {
  const body = h("div");
  if (!locationId && session.locations.length > 0) locationId = session.locations[0].id;
  const refresh = () => {
    if (!locationId) {
      body.replaceChildren(stateBlock("Филиалов нет", "Настройки появятся после добавления филиала."));
      return;
    }
    load(body, () => getJson(`/api/settings?location_id=${locationId}`), renderSettings);
  };
  const view = page("Настройки и подключение", locationPicker(refresh), body);
  refresh();
  return view;
}

function savedLine() {
  return h("p", { class: "notice", role: "status", hidden: true });
}

function renderSettings(data) {
  const target = h("input", { value: data.transfer_target ?? "", required: true, placeholder: "+79990000000", inputmode: "tel" });
  const targetNote = savedLine();
  const packNote = savedLine();
  const show = (note, text, kind) => { note.textContent = text; note.className = `notice ${kind}`; note.hidden = false; };

  async function saveTarget(event) {
    event.preventDefault();
    try {
      await request("PUT", "/api/settings/transfer-target", { location_id: locationId, e164: target.value.trim() });
      show(targetNote, "Номер сохранён.", "notice-ok");
    } catch (error) { if (error.status !== 401) show(targetNote, message(error), "notice-error"); }
  }

  const inputs = data.pack_fields.map((field) => [field, h("input", { value: field.value, maxlength: "500" })]);
  async function savePack(event) {
    event.preventDefault();
    try {
      await request("PUT", "/api/settings/pack", {
        location_id: locationId,
        values: Object.fromEntries(inputs.map(([field, input]) => [field.key, input.value])),
      });
      show(packNote, "Настройки сохранены.", "notice-ok");
    } catch (error) { if (error.status !== 401) show(packNote, message(error), "notice-error"); }
  }

  return h("div", { class: "detail" },
    h("section", { class: "section" },
      h("h2", {}, "Подключение"),
      h("dl", { class: "facts" },
        h("dt", {}, "Номера бота"), h("dd", { class: "num" }, data.connection.numbers.join(", ") || "—"),
        h("dt", {}, "Последний звонок"), h("dd", { class: "num" }, when(data.connection.last_call_at))),
      h("ul", { class: "checklist" }, data.connection.checklist.map((item) =>
        h("li", {}, tag(item.done ? ["Готово", "tag-ok"] : ["Не готово", "tag-warn"]), CHECKLIST[item.id] ?? item.id))),
      h("p", { class: "hint" }, "Переадресацию по занятости, отсутствию ответа и в нерабочее время включают у вашего оператора связи. Не все операторы поддерживают переадресацию по занятости — проверьте её тестовым звонком.")),
    h("section", { class: "section" },
      h("h2", {}, "Перевод на человека"),
      h("form", { class: "form", onsubmit: saveTarget },
        h("label", { class: "field" }, h("span", {}, "Номер для перевода (должен отличаться от номера бота)"), target),
        targetNote,
        h("div", {}, h("button", { class: "btn btn-primary", type: "submit" }, "Сохранить номер")))),
    h("section", { class: "section" },
      h("h2", {}, "Настройки пакета"),
      inputs.length === 0
        ? h("p", { class: "hint" }, "В вашем пакете нет полей, которые можно менять.")
        : h("form", { class: "form", onsubmit: savePack },
            inputs.map(([field, input]) => h("label", { class: "field" }, h("span", {}, field.label), input)),
            packNote,
            h("div", {}, h("button", { class: "btn", type: "submit" }, "Сохранить настройки")))));
}

function reportView() {
  const body = h("div");
  const now = new Date();
  let period = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}`;
  const refresh = () => load(body, () => getJson(withLocation(`/api/report?period=${period}`)), renderReport, {
    when: (data) => data.usage.length === 0 && data.stats.total === 0,
    title: "За этот период данных нет",
    text: "Выберите другой месяц: минуты считаются после завершения звонка.",
  });
  const picker = h("label", { class: "field" }, h("span", {}, "Месяц"),
    h("input", { type: "month", value: period, onchange: (event) => { if (event.target.value) { period = event.target.value; refresh(); } } }));
  const exportLink = session.permissions.includes("usage_export")
    ? h("button", { class: "btn btn-primary", onclick: () => { location.href = `/api/usage/export?period=${period}`; } }, "Выгрузить для счёта")
    : null;
  const view = page("Отчёт и минуты", h("div", { class: "tools" }, locationPicker(refresh), picker, exportLink), body);
  refresh();
  return view;
}

function renderReport(data) {
  return h("div", { class: "detail" },
    h("dl", { class: "facts" },
      h("dt", {}, "Всего звонков"), h("dd", { class: "num" }, String(data.stats.total)),
      h("dt", {}, "Передано человеку"), h("dd", { class: "num" }, String(data.stats.transferred)),
      h("dt", {}, "Создано заявок"), h("dd", { class: "num" }, String(data.stats.requests_created))),
    h("div", { class: "scroll" }, h("table", { class: "ledger" },
      h("thead", {}, h("tr", {}, ["Филиал", "Звонков", "Секунд бота", "Минут к счёту"].map((t) => h("th", {}, t)))),
      h("tbody", {}, data.usage.map((row) => h("tr", {},
        h("td", {}, row.location),
        h("td", { class: "num" }, String(row.calls)),
        h("td", { class: "num" }, String(row.bot_seconds)),
        h("td", { class: "num" }, String(row.billed_minutes))))))),
    h("p", { class: "hint" }, "Считается только время разговора с ботом. Время после перевода на человека не считается. Месяц — по московскому времени."));
}

function noAccessView() {
  return page("Нет доступа к разделам", null,
    h("p", { class: "hint" }, "Для вашей учётной записи не настроены права. Обратитесь к администратору кабинета."));
}

function route() {
  const hash = location.hash || "#/calls";
  const detail = hash.match(/^#\/calls\/([0-9a-f-]{36})$/);
  if (detail) return { view: () => callView(detail[1]), nav: "#/calls" };
  const item = NAV.find((entry) => entry.hash === hash && session.permissions.includes(entry.permission));
  const views = { "#/calls": callsView, "#/requests": requestsView, "#/settings": settingsView, "#/report": reportView };
  if (item) return { view: views[item.hash], nav: item.hash };
  const fallback = NAV.find((entry) => session.permissions.includes(entry.permission));
  if (!fallback) return { view: noAccessView, nav: "" };
  return { view: views[fallback.hash], nav: fallback.hash };
}

function renderShell() {
  const { view, nav } = route();
  const rail = h("aside", { class: "rail" },
    h("div", { class: "brand" }, "Кабинет"),
    h("nav", { class: "nav" }, NAV.filter((entry) => session.permissions.includes(entry.permission)).map((entry) =>
      h("a", { href: entry.hash, "aria-current": entry.hash === nav ? "page" : false }, entry.label))),
    h("div", { class: "rail-foot" },
      h("button", { class: "linkish", onclick: logout }, "Выйти")));
  root.replaceChildren(h("div", { class: "shell" }, rail, view()));
}

async function logout() {
  try { await request("POST", "/api/logout"); } catch { /* the session is dropped either way */ }
  session = null;
  locationId = "";
  renderLogin();
}

function renderLogin() {
  const email = h("input", { type: "email", required: true, autocomplete: "username" });
  const password = h("input", { type: "password", required: true, autocomplete: "current-password" });
  const failure = h("p", { class: "notice notice-error", role: "alert", hidden: true });
  const submit = h("button", { class: "btn btn-primary", type: "submit" }, "Войти");
  async function signIn(event) {
    event.preventDefault();
    failure.hidden = true;
    submit.disabled = true;
    try {
      session = await (await request("POST", "/api/login", { email: email.value, password: password.value })).json();
      renderShell();
    } catch (error) {
      failure.textContent = message(error);
      failure.hidden = false;
      submit.disabled = false;
    }
  }
  root.replaceChildren(h("main", { class: "login" },
    h("form", { onsubmit: signIn },
      h("h1", {}, "Кабинет"),
      h("label", { class: "field" }, h("span", {}, "Почта"), email),
      h("label", { class: "field" }, h("span", {}, "Пароль"), password),
      failure, submit)));
}

async function start() {
  root.replaceChildren(h("div", { class: "main" }, skeleton()));
  try {
    session = await getJson("/api/me");
  } catch (error) {
    if (error.status !== 401) {
      root.replaceChildren(stateBlock("Не удалось открыть кабинет", message(error),
        h("button", { class: "btn", onclick: start }, "Повторить")));
    }
    return;
  }
  renderShell();
}

window.addEventListener("hashchange", () => { if (session) renderShell(); });
start();
