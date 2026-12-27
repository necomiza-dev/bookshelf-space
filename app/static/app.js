/* Корешок — Bookshelf Space: клиентская логика без фреймворков.
 *
 * Что здесь происходит:
 *   1. Тема (localStorage + prefers-color-scheme), переключатель в шапке.
 *   2. Загрузка фото полки и фото новой книги (drag-and-drop + input[type=file]).
 *   3. Канвас: два касания/клика задают линию-границу полки (точки A и B).
 *      Координаты пересчитываются из CSS-пикселей в пиксели исходного изображения
 *      (с учётом DPR, масштаба вписывания contain и натуральных размеров фото)
 *      и нормируются в 0..1 — именно в таком виде они уходят на сервер.
 *   4. POST /predict_shelf и POST /predict_book, отображение результатов,
 *      вердикта «поместится / не поместится» и предупреждений.
 */
(() => {
  'use strict';

  const THEME_KEY = 'bookshelf.theme';
  const MAX_UPLOAD_MB = 20;
  const API_SHELF = '/predict_shelf';
  const API_BOOK = '/predict_book';

  // ------------------------------------------------------------------ //
  // DOM
  // ------------------------------------------------------------------ //

  const $ = (id) => document.getElementById(id);

  const dom = {
    themeToggle: $('themeToggle'),
    themeToggleText: $('themeToggleText'),

    shelfUploadSummary: $('shelfUploadSummary'),
    canvasSummary: $('canvasSummary'),
    resultsSummary: $('resultsSummary'),
    newBookSummary: $('newBookSummary'),

    shelfDrop: $('shelfDrop'),
    shelfInput: $('shelfInput'),
    shelfDropTitle: $('shelfDropTitle'),
    shelfFileMeta: $('shelfFileMeta'),

    canvasStage: $('canvasStage'),
    canvas: $('shelfCanvas'),
    canvasBusy: $('canvasBusy'),
    lineHint: $('lineHint'),
    btnCalc: $('btnCalc'),
    btnCalcText: $('btnCalcText'),
    btnResetLine: $('btnResetLine'),
    btnAddShelf: $('btnAddShelf'),
    calibSummary: $('calibSummary'),
    refCm: $('refCm'),
    showBoxes: $('showBoxes'),

    scaleBadge: $('scaleBadge'),
    resultsIdle: $('resultsIdle'),
    resultsLoading: $('resultsLoading'),
    resultsError: $('resultsError'),
    resultsErrorText: $('resultsErrorText'),
    btnRetryShelf: $('btnRetryShelf'),
    resultsBody: $('resultsBody'),
    shelfTabs: $('shelfTabs'),
    scaleLine: $('scaleLine'),
    resultWarnings: $('resultWarnings'),
    statWidth: $('statWidth'),
    statWidthFlag: $('statWidthFlag'),
    statOccupied: $('statOccupied'),
    statFree: $('statFree'),
    statBook: $('statBook'),
    fitBanner: $('fitBanner'),
    bookCount: $('bookCount'),
    bookChips: $('bookChips'),
    adviceList: $('adviceList'),

    shelfWidthBox: $('shelfWidthBox'),
    shelfWidthCurrent: $('shelfWidthCurrent'),
    manualShelfWidth: $('manualShelfWidth'),
    btnApplyShelfWidth: $('btnApplyShelfWidth'),
    btnAutoShelfWidth: $('btnAutoShelfWidth'),
    shelfWidthHint: $('shelfWidthHint'),

    bookDrop: $('bookDrop'),
    bookInput: $('bookInput'),
    bookDropTitle: $('bookDropTitle'),
    bookFileMeta: $('bookFileMeta'),
    bookRefNote: $('bookRefNote'),
    bookRotateLeft: $('btnRotateLeft'),
    bookRotateRight: $('btnRotateRight'),
    bookRotateNote: $('bookRotateNote'),
    bookIdle: $('bookIdle'),
    bookLoading: $('bookLoading'),
    bookError: $('bookError'),
    bookErrorText: $('bookErrorText'),
    btnRetryBook: $('btnRetryBook'),
    bookResult: $('bookResult'),
    bookStage: $('bookStage'),
    bookCanvas: $('bookCanvas'),
    bookBusy: $('bookBusy'),
    bookBusyLabel: $('bookBusyLabel'),
    bookPickNote: $('bookPickNote'),
    bookNumberLabel: $('bookNumberLabel'),
    bookThickness: $('bookThickness'),
    bookManualBadge: $('bookManualBadge'),
    bookManualNote: $('bookManualNote'),
    bookListWrap: $('bookListWrap'),
    bookList: $('bookList'),
    btnAddBook: $('btnAddBook'),
    btnAddBookText: $('btnAddBookText'),
    bookTotal: $('bookTotal'),
    bookTotalLabel: $('bookTotalLabel'),
    bookTotalThickness: $('bookTotalThickness'),
    bookTotalVerdict: $('bookTotalVerdict'),
    bookEditActions: $('bookEditActions'),
    btnEditThickness: $('btnEditThickness'),
    btnEditThicknessText: $('btnEditThicknessText'),
    btnAutoThickness: $('btnAutoThickness'),
    btnDeleteBook: $('btnDeleteBook'),
    bookEditForm: $('bookEditForm'),
    bookThicknessInput: $('bookThicknessInput'),
    btnApplyThickness: $('btnApplyThickness'),
    btnCancelThickness: $('btnCancelThickness'),
    bookEditHint: $('bookEditHint'),
    btnPickThickness: $('btnPickThickness'),
    btnPickThicknessText: $('btnPickThicknessText'),
    bookSummary: $('bookSummary'),
    bookVerdict: $('bookVerdict'),
    bookWarnings: $('bookWarnings'),
    bookAdvice: $('bookAdvice'),

    toast: $('toast'),
  };

  // ------------------------------------------------------------------ //
  // Состояние
  // ------------------------------------------------------------------ //

  const state = {
    // Фото полки
    img: null,
    imgUrl: null,
    shelfFile: null,
    lines: [],            // [{a:{x,y}|null, b:{x,y}|null}] — координаты нормированы 0..1
    active: -1,           // индекс линии, которую сейчас рисуем (-1 — нет активной)
    hover: null,          // позиция курсора (мышь) для предпросмотра линии

    // Результаты полки
    result: null,
    resultKey: null,
    selectedShelf: 0,
    manualWidths: [],     // ручные длины полок (см) параллельно completeLines(); null — авто
    widthError: '',       // ошибка поля ручной длины полки
    lastError: null,      // {key, message}
    shelfSeq: 0,
    shelfAbort: null,
    shelfRequest: null,   // {seq, key, selectLastShelf}
    shelfTimer: null,

    // Новая книга
    bookFile: null,           // файл, который уходит на сервер (оригинал или повёрнутый)
    bookOriginalFile: null,   // исходный выбранный файл
    bookOriginalImg: null,    // декодированный оригинал
    bookOriginalUrl: null,    // object URL оригинала
    bookRotatedUrl: null,     // object URL повёрнутого растрового фото (если поворот != 0)
    bookImg: null,            // фото, которое показываем и отправляем
    bookRotation: 0,          // 0 / 90 / 180 / 270 — по часовой стрелке
    bookRotating: false,      // идёт подготовка повёрнутого файла
    bookRotateSeq: 0,         // защита от устаревших асинхронных поворотов
    bookSelected: null,       // номер выбранного корешка на фото новой книги (с 1); null — выбрать основной
    bookOverrides: {},        // { [bookIndex]: { thickness: number|null, points: {a,b}|null } }
    bookExtras: [],           // книги, добавленные вручную кнопкой «Добавить и посчитать книгу»
    bookDeleted: [],          // индексы найденных моделью книг, удалённых пользователем (для текущего ответа)
    bookAddMode: false,        // сейчас добавляем новую книгу и отмечаем две её границы
    bookPointMode: false,      // на фото выбираются две точки для замера толщины
    bookPointA: null,          // первая точка замера (0..1), ждём вторую
    bookPointError: '',        // ошибка замера по точкам (подсказка под фото)
    bookEditOpen: false,      // открыта форма ручного ввода толщины
    book: null,
    bookBusy: false,
    bookError: null,
    bookSeq: 0,
    bookAbort: null,
    bookCtx: null,
    bookView: null,       // {w, h, dpr} — размеры канваса разметки новой книги

    // Параметры
    refCm: 21,
    showBoxes: true,

    // Канвас
    ctx: null,
    view: null,           // {w, h, dpr} — размеры в CSS-пикселях и DPR

    // Мелкое состояние UI
    hintOverride: null,
    hintTimer: null,
  };

  // ------------------------------------------------------------------ //
  // Утилиты
  // ------------------------------------------------------------------ //

  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  const round4 = (v) => Math.round(v * 1e4) / 1e4;

  const numberFormat = (min, max) => new Intl.NumberFormat('ru-RU', {
    minimumFractionDigits: min,
    maximumFractionDigits: max,
  });
  const fmt0 = (v) => numberFormat(0, 0).format(Number(v));
  /** Сантиметры в интерфейсе: от 0 до 2 знаков после запятой (как точность API 0,01 см). */
  const fmtCm = (v) => numberFormat(0, 2).format(Number(v));
  const fmt2 = (v) => numberFormat(2, 2).format(Number(v));
  const round2 = (v) => Math.round((Number(v) + Number.EPSILON) * 100) / 100;

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return '';
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
    return `${Math.max(1, Math.round(bytes / 1024))} КБ`;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  class ApiError extends Error {}

  function extractApiError(payload, status) {
    const detail = payload && payload.detail;
    if (detail && typeof detail === 'object' && typeof detail.message === 'string') {
      return detail.message;
    }
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (status === 413) return 'Файл слишком большой. Сожмите фото или уменьшите разрешение.';
    if (status === 503) return 'Модель ещё не готова или не обучена. Попробуйте чуть позже.';
    if (status === 502 || status === 504) return 'Сервер не ответил вовремя (возможен холодный старт). Попробуйте ещё раз.';
    return `Сервер вернул ошибку ${status}. Попробуйте ещё раз.`;
  }

  // ------------------------------------------------------------------ //
  // Тема
  // ------------------------------------------------------------------ //

  function currentTheme() {
    return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
  }

  function storedTheme() {
    try {
      const value = localStorage.getItem(THEME_KEY);
      return value === 'light' || value === 'dark' ? value : null;
    } catch (err) {
      return null;
    }
  }

  function updateThemeToggle() {
    const theme = currentTheme();
    const next = theme === 'dark' ? 'светлую' : 'тёмную';
    dom.themeToggle.setAttribute('aria-label', `Включить ${next} тему`);
    dom.themeToggle.setAttribute('title', `Включить ${next} тему`);
    dom.themeToggle.setAttribute('aria-pressed', theme === 'light' ? 'true' : 'false');
    dom.themeToggleText.textContent = theme === 'dark' ? 'Светлая тема' : 'Тёмная тема';
  }

  function applyTheme(theme, persist) {
    const value = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', value);
    if (persist) {
      try {
        localStorage.setItem(THEME_KEY, value);
      } catch (err) {
        /* приватный режим — тема просто не запомнится */
      }
    }
    updateThemeToggle();
    scheduleDraw(); // цвета канваса читаются из CSS-переменных темы
  }

  function initTheme() {
    updateThemeToggle();
    dom.themeToggle.addEventListener('click', () => {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark', true);
    });
    // Если пользователь ещё не выбирал тему вручную — следуем за системой.
    if (window.matchMedia) {
      const mq = window.matchMedia('(prefers-color-scheme: light)');
      const onChange = (event) => {
        if (!storedTheme()) applyTheme(event.matches ? 'light' : 'dark', false);
      };
      if (mq.addEventListener) mq.addEventListener('change', onChange);
      else if (mq.addListener) mq.addListener(onChange);
    }
  }

  // ------------------------------------------------------------------ //
  // Линии и ключи запросов
  // ------------------------------------------------------------------ //

  function completeLines() {
    return state.lines.filter((line) => line.a && line.b);
  }

  /** Ручные длины полок, выровненные по completeLines(): null — автоматический расчёт. */
  function manualWidthsForLines() {
    return completeLines().map((_, index) => {
      const value = state.manualWidths[index];
      return value == null ? null : round2(value);
    });
  }

  /** Ключ текущего запроса: линии + параметры калибровки + ручные длины полок. */
  function currentKey() {
    const lines = completeLines()
      .map((l) => [l.a.x, l.a.y, l.b.x, l.b.y].map((v) => v.toFixed(4)).join(','))
      .join(';');
    const widths = manualWidthsForLines().map((v) => (v == null ? '' : v)).join(',');
    return `${lines}|${state.refCm ?? ''}|${widths}`;
  }

  function freshShelf() {
    if (!state.result || state.resultKey !== currentKey()) return null;
    const shelves = state.result.shelves;
    if (!shelves || !shelves.length) return null;
    const idx = Math.min(Math.max(0, state.selectedShelf), shelves.length - 1);
    return { result: state.result, shelves, idx, shelf: shelves[idx] };
  }

  // ------------------------------------------------------------------ //
  // Канвас: размеры, отрисовка
  // ------------------------------------------------------------------ //

  /** Прямоугольник, в который вписано изображение (object-fit: contain) в CSS-пикселях. */
  function containRect(img, view) {
    if (!img || !view || !view.w || !view.h) return null;
    const iw = img.naturalWidth || 1;
    const ih = img.naturalHeight || 1;
    const scale = Math.min(view.w / iw, view.h / ih);
    const w = iw * scale;
    const h = ih * scale;
    return { x: (view.w - w) / 2, y: (view.h - h) / 2, w, h };
  }

  function fitRect() {
    return containRect(state.img, state.view);
  }

  function resizeCanvas() {
    const canvas = dom.canvas;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return; // канвас скрыт (нет фото)
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const bw = Math.round(rect.width * dpr);
    const bh = Math.round(rect.height * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    state.view = { w: rect.width, h: rect.height, dpr };
    drawCanvas();
  }

  let drawFrame = 0;
  function scheduleDraw() {
    if (drawFrame) return;
    drawFrame = window.requestAnimationFrame(() => {
      drawFrame = 0;
      drawCanvas();
      drawBookCanvas();
    });
  }

  /** Цвета канваса берутся из CSS-переменных активной темы (без хардкода). */
  function canvasTokens() {
    const cs = getComputedStyle(document.documentElement);
    const get = (name) => cs.getPropertyValue(name).trim();
    return {
      canvasBg: get('--canvas-bg'),
      teal: get('--teal'),
      frameBook: get('--frame-book'),
      gold: get('--gold'),
      goldSoft: get('--gold-soft'),
      photoInk: get('--text-on-photo'),
      photoScrim: get('--photo-scrim'),
      markerInk: get('--btn-gold-fg'),
    };
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const radius = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawTag(ctx, text, x, y, tokens, place, view, avoid) {
    const bounds = view || state.view;
    if (!bounds) return false;
    ctx.save();
    ctx.font = '600 11px system-ui, -apple-system, "Segoe UI", sans-serif';
    const padX = 6;
    const tagH = 19;
    const tagW = ctx.measureText(text).width + padX * 2;
    let left = x - tagW / 2;
    let top;
    if (place === 'under') top = y + 6;             // под рамкой (например, подпись корешка)
    else if (place === 'below') top = y - tagH;     // над точкой/рамкой
    else top = y - tagH - 6;
    const maxLeft = Math.max(4, bounds.w - tagW - 4);
    const maxTop = Math.max(4, bounds.h - tagH - 4);
    left = Math.min(Math.max(4, left), maxLeft);
    top = Math.min(Math.max(4, top), maxTop);
    if (avoid) {
      const gap = 3;
      const rect = { left, top, right: left + tagW, bottom: top + tagH };
      for (const other of avoid) {
        if (
          rect.left < other.right + gap &&
          rect.right > other.left - gap &&
          rect.top < other.bottom + gap &&
          rect.bottom > other.top - gap
        ) {
          ctx.restore();
          return false;
        }
      }
      avoid.push(rect);
    }
    roundRectPath(ctx, left, top, tagW, tagH, 6);
    ctx.fillStyle = tokens.photoScrim;
    ctx.fill();
    ctx.fillStyle = tokens.photoInk;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, left + padX, top + tagH / 2 + 0.5);
    ctx.restore();
    return true;
  }

  function drawSegment(ctx, a, b, color, casing, width) {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.strokeStyle = casing;
    ctx.lineWidth = width + 3;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    ctx.restore();
  }

  function drawMarker(ctx, p, letter, fill, tokens, radius) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = tokens.photoScrim;
    ctx.stroke();
    ctx.fillStyle = tokens.markerInk;
    ctx.font = '700 11px system-ui, -apple-system, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(letter, p.x, p.y + 0.5);
    ctx.restore();
  }

  const bboxKey = (bbox) => bbox.map((v) => Number(v).toFixed(3)).join(',');

  function drawCanvas() {
    const ctx = state.ctx;
    const view = state.view;
    if (!ctx || !view || !view.w || !view.h) return;

    // Рисуем в CSS-пикселях: трансформация учитывает DPR (backing store больше в dpr раз).
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.clearRect(0, 0, view.w, view.h);

    const tokens = canvasTokens();
    ctx.fillStyle = tokens.canvasBg;
    ctx.fillRect(0, 0, view.w, view.h);

    const img = state.img;
    if (!img) return;
    const r = fitRect();
    if (!r) return;

    const iw = img.naturalWidth || 1;
    const ih = img.naturalHeight || 1;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, r.x, r.y, r.w, r.h);

    // Нормированная точка (0..1) → CSS-пиксели канваса.
    const toCss = (x, y) => ({ x: r.x + x * r.w, y: r.y + y * r.h });
    // Пиксель исходного изображения → CSS-пиксели канваса.
    const pxToCss = (px, py) => ({ x: r.x + (px / iw) * r.w, y: r.y + (py / ih) * r.h });

    const fresh = freshShelf();
    const shelfIdx = fresh ? fresh.idx : -1;
    const shelf = fresh ? fresh.shelf : null;

    // 1. Полоса захвата выбранной полки (±tolerance вокруг линии).
    if (fresh && shelf) {
      const band = (fresh.result.tolerance_px / ih) * r.h;
      const a = toCss(shelf.line.x1, shelf.line.y1);
      const b = toCss(shelf.line.x2, shelf.line.y2);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(a.x, a.y - band);
      ctx.lineTo(b.x, b.y - band);
      ctx.lineTo(b.x, b.y + band);
      ctx.lineTo(a.x, a.y + band);
      ctx.closePath();
      ctx.fillStyle = tokens.goldSoft;
      ctx.fill();
      ctx.restore();
    }

    // 2. Рамки детекций: корешки (Teal) и эталон (Fawn Gold, пунктир).
    if (fresh && state.showBoxes) {
      const selectedBooks = new Map(
        (shelf ? shelf.books : []).map((book) => [bboxKey(book.bbox_norm), book])
      );
      for (const det of fresh.result.detections) {
        const p1 = pxToCss(det.bbox[0], det.bbox[1]);
        const p2 = pxToCss(det.bbox[2], det.bbox[3]);
        const x = p1.x;
        const y = p1.y;
        const w = Math.max(1, p2.x - p1.x);
        const h = Math.max(1, p2.y - p1.y);

        if (det.class_name === 'reference_object') {
          ctx.save();
          ctx.strokeStyle = tokens.gold;
          ctx.lineWidth = 2.2;
          ctx.setLineDash([7, 5]);
          ctx.strokeRect(x, y, w, h);
          ctx.restore();
          drawTag(ctx, `эталон · ${Math.round(det.confidence * 100)}%`, x + w / 2, y - 3, tokens, 'below');
          continue;
        }

        const key = bboxKey(det.bbox_norm);
        const book = selectedBooks.get(key);
        ctx.save();
        ctx.strokeStyle = tokens.frameBook;
        ctx.globalAlpha = shelf && !book ? 0.7 : 1;
        ctx.lineWidth = book ? 2.4 : 1.8;
        ctx.strokeRect(x + 0.5, y + 0.5, Math.max(1, w - 1), Math.max(1, h - 1));
        ctx.restore();
        if (book && w >= 34) {
          drawTag(ctx, `${fmtCm(book.thickness_cm)} см`, x + w / 2, y - 3, tokens, 'below');
        }
      }
    }

    // 3. Готовые линии полок.
    const complete = completeLines();
    complete.forEach((line, k) => {
      const selected = !!fresh && k === shelfIdx;
      const a = toCss(line.a.x, line.a.y);
      const b = toCss(line.b.x, line.b.y);
      drawSegment(ctx, a, b, selected ? tokens.gold : tokens.teal, tokens.photoScrim, selected ? 4 : 3);
      drawMarker(ctx, a, 'A', tokens.gold, tokens, 9);
      drawMarker(ctx, b, 'B', tokens.teal, tokens, 9);
      if (fresh && fresh.shelves[k]) {
        const label = `Полка ${k + 1} · ${fmtCm(fresh.shelves[k].width_cm)}\u00A0см`;
        drawTag(ctx, label, (a.x + b.x) / 2, Math.min(a.y, b.y) - 2, tokens, 'above');
      }
    });

    // 4. Активная (незавершённая) линия и предпросмотр для мыши.
    const activeLine = state.active >= 0 ? state.lines[state.active] : null;
    if (activeLine && activeLine.a) {
      const a = toCss(activeLine.a.x, activeLine.a.y);
      if (state.hover) {
        const h = toCss(state.hover.x, state.hover.y);
        ctx.save();
        ctx.setLineDash([6, 6]);
        ctx.lineWidth = 2;
        ctx.strokeStyle = tokens.photoInk;
        ctx.globalAlpha = 0.85;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(h.x, h.y);
        ctx.stroke();
        ctx.restore();
      }
      drawMarker(ctx, a, 'A', tokens.gold, tokens, 10);
    }
  }

  // ------------------------------------------------------------------ //
  // Канвас новой книги: фото с рамками; в режиме замера — выбор двух точек
  // ------------------------------------------------------------------ //

  function setBookStageRatio(img) {
    if (!dom.bookStage || !img) return;
    const w = img.naturalWidth || 3;
    const h = img.naturalHeight || 4;
    dom.bookStage.style.setProperty('--book-ratio', String(w / h));
  }

  function resizeBookCanvas() {
    const canvas = dom.bookCanvas;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return; // канвас скрыт (нет результата/фото)
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const bw = Math.round(rect.width * dpr);
    const bh = Math.round(rect.height * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    state.bookView = { w: rect.width, h: rect.height, dpr };
    drawBookCanvas();
  }

  /** Фото новой книги с рамками: эталон — Fawn Gold пунктиром, корешок — Teal. */
  function drawBookCanvas() {
    const ctx = state.bookCtx;
    const view = state.bookView;
    if (!ctx || !view || !view.w || !view.h) return;

    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.clearRect(0, 0, view.w, view.h);

    const tokens = canvasTokens();
    ctx.fillStyle = tokens.canvasBg;
    ctx.fillRect(0, 0, view.w, view.h);

    const img = state.bookImg;
    const data = state.book;
    if (!img || !data) return;
    const r = containRect(img, view);
    if (!r) return;

    const iw = img.naturalWidth || 1;
    const ih = img.naturalHeight || 1;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, r.x, r.y, r.w, r.h);

    const pxToCss = (px, py) => ({ x: r.x + (px / iw) * r.w, y: r.y + (py / ih) * r.h });
    const boxFromBbox = (bbox) => {
      const p1 = pxToCss(bbox[0], bbox[1]);
      const p2 = pxToCss(bbox[2], bbox[3]);
      return { x: p1.x, y: p1.y, w: Math.max(1, p2.x - p1.x), h: Math.max(1, p2.y - p1.y) };
    };

    // Эталон: пунктирная рамка Fawn Gold и подпись с уверенностью.
    const ref = data.reference;
    if (ref && ref.found && Array.isArray(ref.bbox) && ref.bbox.length === 4) {
      const box = boxFromBbox(ref.bbox);
      ctx.save();
      ctx.strokeStyle = tokens.gold;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([7, 5]);
      ctx.strokeRect(box.x, box.y, box.w, box.h);
      ctx.restore();
      const conf = ref.confidence != null ? ` · ${Math.round(ref.confidence * 100)}%` : '';
      drawTag(ctx, `эталон${conf}`, box.x + box.w / 2, box.y - 3, tokens, 'below', view);
    }

    const normToCss = (p) => ({ x: r.x + p.x * r.w, y: r.y + p.y * r.h });
    const picking = state.bookPointMode;

    // Корешки на фото: выбранный — яркой рамкой, остальные — чуть приглушённее.
    // Пока идёт выбор двух точек, рамки скрываем, чтобы не отвлекали.
    const books = bookList();
    const selected = books.find((item) => item.index === state.bookSelected) || books[0] || null;
    const selectedIndex = selected ? selected.index : null;
    const multiple = books.length > 1;
    const selectedAuto = selectedIndex != null ? autoBookThickness(selectedIndex) : data.thickness_cm;
    const selectedEffective = selectedIndex != null ? effectiveBookThickness(selectedIndex) : data.thickness_cm;
    const selectedManual = selectedIndex != null ? bookThicknessIsManual(selectedIndex) : false;
    // После замера по точкам вместо рамки выбранного корешка показываем отрезок A–B.
    const selectedOverride = selectedIndex != null ? bookOverride(selectedIndex) : null;
    const manualPoints = selectedOverride && selectedOverride.points ? selectedOverride.points : null;

    if (!picking) {
      // Подписи соседних корешков не должны налезать друг на друга: если полная
      // подпись с толщиной не помещается, пробуем короткий номер, иначе пропускаем.
      const tagRects = [];
      for (const item of books) {
        if (!item || !Array.isArray(item.bbox) || item.bbox.length !== 4) continue;
        if (selected && item.index === selected.index) continue;
        const box = boxFromBbox(item.bbox);
        ctx.save();
        ctx.strokeStyle = tokens.frameBook;
        ctx.globalAlpha = 0.9;
        ctx.lineWidth = 2;
        ctx.strokeRect(box.x + 0.5, box.y + 0.5, Math.max(1, box.w - 1), Math.max(1, box.h - 1));
        ctx.restore();
        const itemThickness = effectiveBookThickness(item.index);
        const full = itemThickness != null
          ? `№${item.index} · ${fmtCm(itemThickness)} см`
          : `№${item.index}`;
        const placed = drawTag(ctx, full, box.x + box.w / 2, box.y - 3, tokens, 'below', view, tagRects);
        if (!placed) {
          drawTag(ctx, `№${item.index}`, box.x + box.w / 2, box.y - 3, tokens, 'below', view, tagRects);
        }
      }
    }

    const selectedLabelPrefix = multiple && selected ? `Книга ${selected.index} · ` : 'корешок · ';
    if (!picking && manualPoints && manualPoints.a && manualPoints.b) {
      const a = normToCss(manualPoints.a);
      const b = normToCss(manualPoints.b);
      drawSegment(ctx, a, b, tokens.teal, tokens.photoScrim, 3);
      drawMarker(ctx, a, 'A', tokens.gold, tokens, 9);
      drawMarker(ctx, b, 'B', tokens.teal, tokens, 9);
      const label = `${selectedLabelPrefix}${fmtCm(selectedEffective)} см · вручную`;
      drawTag(ctx, label, (a.x + b.x) / 2, Math.max(a.y, b.y) + 8, tokens, 'under', view);
    } else if (!picking && selected && Array.isArray(selected.bbox) && selected.bbox.length === 4) {
      const box = boxFromBbox(selected.bbox);
      ctx.save();
      ctx.strokeStyle = tokens.frameBook;
      ctx.lineWidth = 2.6;
      ctx.strokeRect(box.x + 0.5, box.y + 0.5, Math.max(1, box.w - 1), Math.max(1, box.h - 1));
      ctx.restore();
      const label = selectedManual
        ? `${selectedLabelPrefix}${fmtCm(selectedEffective)} см · вручную`
        : `${selectedLabelPrefix}${fmtCm(selectedAuto)} см`;
      drawTag(
        ctx,
        label,
        box.x + box.w / 2,
        box.y + box.h - 1,
        tokens,
        'under',
        view
      );
    }

    // Режим выбора двух точек: первая точка A и горизонтальная направляющая
    // на её уровне — вторая точка ставится на той же высоте у другой границы.
    if (picking && state.bookPointA) {
      const a = normToCss(state.bookPointA);
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = tokens.teal;
      ctx.beginPath();
      ctx.moveTo(r.x + 2, a.y);
      ctx.lineTo(r.x + r.w - 2, a.y);
      ctx.stroke();
      ctx.restore();
      drawMarker(ctx, a, 'A', tokens.gold, tokens, 10);
    }
  }

  /**
   * Экранные координаты указателя → нормированные координаты изображения 0..1.
   *
   * 1) clientX/Y → CSS-пиксели внутри канваса;
   * 2) CSS-пиксели → пиксели исходного изображения: вычитаем поля вписывания (fit)
   *    и умножаем на naturalWidth / отображаемую ширину (масштаб отображения);
   * 3) делим на naturalWidth/naturalHeight → 0..1.
   * DPR входит в размер backing store канваса (canvas.width = CSS-ширина × dpr),
   * поэтому в формуле он сокращается; для наглядности пересчёт идёт через
   * backing-пиксели: deviceX = cssX × dpr, затем / dpr.
   */
  function pointerToNormalized(event) {
    const r = fitRect();
    if (!r) return null;
    const rect = dom.canvas.getBoundingClientRect();
    const dpr = state.view.dpr || 1;
    const cssX = event.clientX - rect.left;
    const cssY = event.clientY - rect.top;
    const deviceX = cssX * dpr;
    const deviceY = cssY * dpr;
    const sourceX = ((deviceX / dpr - r.x) / r.w) * state.img.naturalWidth;
    const sourceY = ((deviceY / dpr - r.y) / r.h) * state.img.naturalHeight;
    const nx = sourceX / state.img.naturalWidth;
    const ny = sourceY / state.img.naturalHeight;
    if (!Number.isFinite(nx) || !Number.isFinite(ny) || nx < 0 || nx > 1 || ny < 0 || ny > 1) {
      return null; // касание вне изображения (поля вписывания)
    }
    return { x: clamp01(nx), y: clamp01(ny) };
  }

  /** Экранные координаты указателя → нормированные 0..1 на фото новой книги. */
  function bookPointerToNormalized(event) {
    const view = state.bookView;
    const img = state.bookImg;
    if (!view || !view.w || !view.h || !img) return null;
    const r = containRect(img, view);
    if (!r) return null;
    const rect = dom.bookCanvas.getBoundingClientRect();
    const nx = (event.clientX - rect.left - r.x) / r.w;
    const ny = (event.clientY - rect.top - r.y) / r.h;
    if (!Number.isFinite(nx) || !Number.isFinite(ny) || nx < 0 || nx > 1 || ny < 0 || ny > 1) {
      return null; // касание вне изображения (поля вписывания)
    }
    return { x: clamp01(nx), y: clamp01(ny) };
  }

  // ------------------------------------------------------------------ //
  // Взаимодействие с канвасом: pointerdown/pointerup (мышь + сенсор + перо)
  // ------------------------------------------------------------------ //

  let press = null;
  let bookPress = null;

  function handleTap(point) {
    let idx = state.active;
    if (idx === -1 || !state.lines[idx]) {
      state.lines.push({ a: null, b: null }); // новое касание после готовой линии — начинаем следующую полку
      idx = state.lines.length - 1;
      state.active = idx;
    }
    const line = state.lines[idx];

    if (!line.a) {
      line.a = point;
      renderControls();
      scheduleDraw();
      return;
    }

    const dx = point.x - line.a.x;
    const dy = point.y - line.a.y;
    if (Math.hypot(dx, dy) < 0.02) {
      flashHint('Точки слишком близко: коснитесь изображения дальше от первой точки.');
      return;
    }

    line.b = point;
    state.active = -1;
    state.hover = null;
    // После ответа выберем только что нарисованную полку (последнюю в списке).
    state.selectedShelf = Number.MAX_SAFE_INTEGER;
    renderAll();
    requestShelf({ selectLastShelf: true });
  }

  function bindCanvas() {
    const canvas = dom.canvas;
    state.ctx = canvas.getContext('2d');
    state.bookCtx = dom.bookCanvas.getContext('2d');

    canvas.addEventListener('pointerdown', (event) => {
      if (!state.img) return;
      if (event.pointerType === 'mouse' && event.button !== 0) return;
      event.preventDefault();
      press = { id: event.pointerId, x: event.clientX, y: event.clientY, t: performance.now() };
      try {
        canvas.setPointerCapture(event.pointerId);
      } catch (err) {
        /* не критично */
      }
    });

    canvas.addEventListener('pointerup', (event) => {
      if (!press || press.id !== event.pointerId) return;
      const dx = event.clientX - press.x;
      const dy = event.clientY - press.y;
      const elapsed = performance.now() - press.t;
      press = null;
      try {
        canvas.releasePointerCapture(event.pointerId);
      } catch (err) {
        /* не критично */
      }
      // Касание = короткое нажатие без перетаскивания; свайп не ставит точку.
      if (Math.hypot(dx, dy) > 12 || elapsed > 900) return;
      const point = pointerToNormalized(event);
      if (!point) {
        flashHint('Касание вне фото: коснитесь самого изображения.');
        return;
      }
      handleTap(point);
    });

    canvas.addEventListener('pointercancel', () => {
      press = null;
    });

    // Предпросмотр линии от точки A до курсора (только для мыши).
    canvas.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'mouse' || !state.img) return;
      const activeLine = state.active >= 0 ? state.lines[state.active] : null;
      const next = activeLine && activeLine.a ? pointerToNormalized(event) : null;
      const changed = (!!next !== !!state.hover) || (next && state.hover && (next.x !== state.hover.x || next.y !== state.hover.y));
      if (changed) {
        state.hover = next;
        scheduleDraw();
      }
    });

    canvas.addEventListener('pointerleave', () => {
      if (state.hover) {
        state.hover = null;
        scheduleDraw();
      }
    });

    canvas.addEventListener('contextmenu', (event) => event.preventDefault());

    // Ручной замер толщины: два коротких касания/клика по фото новой книги.
    const bookCanvas = dom.bookCanvas;
    bookCanvas.addEventListener('pointerdown', (event) => {
      if (!state.bookPointMode) return;
      if (event.pointerType === 'mouse' && event.button !== 0) return;
      event.preventDefault();
      bookPress = { id: event.pointerId, x: event.clientX, y: event.clientY };
      try {
        bookCanvas.setPointerCapture(event.pointerId);
      } catch (err) {
        /* не критично */
      }
    });

    bookCanvas.addEventListener('pointerup', (event) => {
      if (!bookPress || bookPress.id !== event.pointerId) return;
      const dx = event.clientX - bookPress.x;
      const dy = event.clientY - bookPress.y;
      bookPress = null;
      try {
        bookCanvas.releasePointerCapture(event.pointerId);
      } catch (err) {
        /* не критично */
      }
      if (!state.bookPointMode) return;
      // Свайп/перетаскивание — не точка: ставим только короткое касание без сдвига.
      if (Math.hypot(dx, dy) > 14) return;
      const point = bookPointerToNormalized(event);
      if (!point) return; // касание мимо изображения (поля вписывания)
      handleBookPointTap(point);
    });

    bookCanvas.addEventListener('pointercancel', () => {
      bookPress = null;
    });

    if ('ResizeObserver' in window) {
      const observer = new ResizeObserver(() => resizeCanvas());
      observer.observe(dom.canvasStage);
      const bookObserver = new ResizeObserver(() => resizeBookCanvas());
      bookObserver.observe(dom.bookStage);
    }
    window.addEventListener('resize', resizeCanvas);
    window.addEventListener('resize', resizeBookCanvas);
  }

  // ------------------------------------------------------------------ //
  // Кнопки канваса и подсказка
  // ------------------------------------------------------------------ //

  function baseHint() {
    const complete = completeLines();
    if (!state.img) {
      return 'Загрузите фото полки, затем коснитесь изображения в двух местах — граница полки.';
    }
    if (state.active >= 0) {
      const line = state.lines[state.active];
      if (line && !line.a) {
        return `Полка ${state.active + 1}: коснитесь первой точки (A) на нижней кромке корешков.`;
      }
      return `Полка ${state.active + 1}: коснитесь второй точки (B) — линия пройдёт от A до B.`;
    }
    if (!complete.length) {
      return 'Коснитесь двух мест на фото: A и B — граница полки по нижней кромке корешков.';
    }
    return `Линий готово: ${complete.length}. Коснитесь фото, чтобы добавить ещё полку, или нажмите «Сбросить линию».`;
  }

  function flashHint(text) {
    state.hintOverride = text;
    window.clearTimeout(state.hintTimer);
    state.hintTimer = window.setTimeout(() => {
      state.hintOverride = null;
      state.hintTimer = null;
      renderControls();
    }, 2800);
    renderControls();
  }

  function addEmptyShelf() {
    if (!state.img) {
      flashHint('Сначала загрузите фото полки.');
      return;
    }
    const activeLine = state.active >= 0 ? state.lines[state.active] : null;
    if (activeLine && activeLine.a) {
      flashHint('Сначала завершите текущую линию вторым касанием (точка B).');
      return;
    }
    if (activeLine && !activeLine.a) {
      flashHint(`Полка ${state.active + 1} уже добавлена — коснитесь первой точки на изображении.`);
      return;
    }
    state.lines.push({ a: null, b: null });
    state.active = state.lines.length - 1;
    state.hover = null;
    renderControls();
    scheduleDraw();
  }

  function resetLine() {
    if (!state.lines.length) return;
    if (state.active >= 0) {
      state.lines.splice(state.active, 1);
      state.active = -1;
    } else {
      state.lines.pop();
    }
    state.hover = null;
    window.clearTimeout(state.shelfTimer);
    state.shelfTimer = null;

    const complete = completeLines();
    state.manualWidths = state.manualWidths.slice(0, complete.length);
    state.widthError = '';
    if (!complete.length) {
      // Линий не осталось — отменяем запросы и очищаем результат.
      if (state.shelfAbort) state.shelfAbort.abort();
      state.shelfSeq += 1;
      state.shelfAbort = null;
      state.shelfRequest = null;
      state.result = null;
      state.resultKey = null;
      state.lastError = null;
      state.selectedShelf = 0;
      state.manualWidths = [];
    } else if (currentKey() !== state.resultKey || state.lastError) {
      state.shelfTimer = window.setTimeout(() => {
        state.shelfTimer = null;
        requestShelf();
      }, 40);
    }
    renderAll();
  }

  // ------------------------------------------------------------------ //
  // Параметры эталона и масштаба
  // ------------------------------------------------------------------ //

  function parseNumberInput(value) {
    const raw = String(value).replace(',', '.').trim();
    if (!raw) return null;
    const number = Number(raw);
    return Number.isFinite(number) ? number : NaN;
  }

  function updateCalibrationLabels() {
    const refText = state.refCm != null ? `${fmtCm(state.refCm)} см` : '—';
    dom.calibSummary.textContent = `A4 · ${refText}`;
    dom.bookRefNote.textContent = `Лист A4: ${refText}`;
  }

  function onReferenceLengthChanged(commit) {
    const value = parseNumberInput(dom.refCm.value);
    const valid = value !== null && !Number.isNaN(value) && value >= 0.5 && value <= 500;
    dom.refCm.toggleAttribute('aria-invalid', !valid && value !== null);
    if (!valid) {
      if (commit) {
        toast('Выберите ориентацию листа A4: 21 см (портрет) или 29,7 см (альбом).');
        dom.refCm.value = String(state.refCm ?? 21);
        dom.refCm.removeAttribute('aria-invalid');
      }
      return;
    }
    dom.refCm.removeAttribute('aria-invalid');
    if (state.refCm === value) return;
    state.refCm = value;
    updateCalibrationLabels();
    if (commit && completeLines().length) scheduleShelfRequest(200);
  }

  function scheduleShelfRequest(delay) {
    window.clearTimeout(state.shelfTimer);
    state.shelfTimer = window.setTimeout(() => {
      state.shelfTimer = null;
      requestShelf();
    }, delay);
  }

  // ------------------------------------------------------------------ //
  // Запросы к API
  // ------------------------------------------------------------------ //

  async function requestShelf(options = {}) {
    const selectLastShelf = !!options.selectLastShelf;
    const lines = completeLines();
    if (!state.img || !state.shelfFile || !lines.length) return;

    window.clearTimeout(state.shelfTimer);
    state.shelfTimer = null;
    if (state.shelfAbort) state.shelfAbort.abort();

    const seq = ++state.shelfSeq;
    const key = currentKey();
    const controller = new AbortController();
    state.shelfAbort = controller;
    state.shelfRequest = { seq, key, selectLastShelf };
    state.lastError = null;
    renderAll();

    const form = new FormData();
    form.append('image', state.shelfFile, state.shelfFile.name || 'shelf.jpg');
    form.append('lines', JSON.stringify(lines.map(({ a, b }) => ({
      x1: round4(a.x), y1: round4(a.y), x2: round4(b.x), y2: round4(b.y),
    }))));
    if (state.refCm != null) form.append('reference_cm', String(state.refCm));
    const widths = manualWidthsForLines();
    if (widths.some((value) => value != null)) {
      form.append('manual_shelf_widths_cm', JSON.stringify(widths));
    }

    try {
      const response = await fetch(API_SHELF, { method: 'POST', body: form, signal: controller.signal });
      const payload = await response.json().catch(() => null);
      if (seq !== state.shelfSeq) return;
      if (!response.ok) throw new ApiError(extractApiError(payload, response.status));

      state.result = payload;
      state.resultKey = key;
      state.lastError = null;
      const count = payload.shelves.length;
      if (selectLastShelf) state.selectedShelf = count - 1;
      state.selectedShelf = Math.min(Math.max(0, state.selectedShelf), Math.max(0, count - 1));
    } catch (error) {
      if (error && error.name === 'AbortError') return;
      if (seq !== state.shelfSeq) return;
      state.lastError = {
        key,
        message: error instanceof ApiError
          ? error.message
          : 'Сеть недоступна или сервер не отвечает. Проверьте подключение и попробуйте ещё раз.',
      };
    } finally {
      if (seq === state.shelfSeq) {
        state.shelfAbort = null;
        state.shelfRequest = null;
        renderAll();
      }
    }
  }

  async function requestBook() {
    if (!state.bookFile) return;
    // Новый расчёт — выходим из ручной формы и режима выбора точек:
    // результат относится к новому снимку/повороту, старые точки не актуальны.
    cancelBookPicking();
    bookPress = null;
    state.bookEditOpen = false;
    resetBookEditHint();
    if (state.bookAbort) state.bookAbort.abort();
    // Индексы корешков относятся к конкретному ответу модели: после поворота
    // или повторного расчёта удалённые ранее книги могут получить другие номера.
    state.bookDeleted = [];

    const seq = ++state.bookSeq;
    const controller = new AbortController();
    state.bookAbort = controller;
    state.bookBusy = true;
    state.bookError = null;
    renderBook();
    renderResults();
    renderControls();

    const form = new FormData();
    // state.bookFile — оригинал или повёрнутый на 90° растр (см. rotateBook).
    form.append('image', state.bookFile, state.bookFile.name || 'book.jpg');
    if (state.refCm != null) form.append('reference_cm', String(state.refCm));

    try {
      const response = await fetch(API_BOOK, { method: 'POST', body: form, signal: controller.signal });
      const payload = await response.json().catch(() => null);
      if (seq !== state.bookSeq) return;
      if (!response.ok) throw new ApiError(extractApiError(payload, response.status));
      state.book = payload;
      state.bookError = null;
      reconcileBookExtras();
      const books = serverBooks(payload);
      const primary = payload.book && payload.book.index != null
        ? payload.book.index
        : (books[0] ? books[0].index : 1);
      if (!bookList().some((item) => item.index === state.bookSelected)) {
        state.bookSelected = primary;
      }
    } catch (error) {
      if (error && error.name === 'AbortError') return;
      if (seq !== state.bookSeq) return;
      state.book = null;
      state.bookError = error instanceof ApiError
        ? error.message
        : 'Сеть недоступна или сервер не отвечает. Проверьте подключение и попробуйте ещё раз.';
    } finally {
      if (seq === state.bookSeq) {
        state.bookBusy = false;
        state.bookAbort = null;
        renderBook();
        renderResults();
        renderControls();
      }
    }
  }

  // ------------------------------------------------------------------ //
  // Загрузка файлов
  // ------------------------------------------------------------------ //

  function validateImageFile(file) {
    if (!file) return 'Файл не выбран.';
    const isImage = file.type
      ? file.type.startsWith('image/')
      : /\.(jpe?g|png|webp|bmp)$/i.test(file.name || '');
    if (!isImage) return 'Нужен файл изображения: JPG, PNG или WEBP.';
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
      return `Файл больше ${MAX_UPLOAD_MB} МБ — сожмите фото или уменьшите разрешение.`;
    }
    return null;
  }

  function loadShelfFile(file) {
    const problem = validateImageFile(file);
    if (problem) {
      toast(problem);
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      // Сбрасываем прошлое фото и все незавершённые запросы.
      if (state.imgUrl) URL.revokeObjectURL(state.imgUrl);
      if (state.shelfAbort) state.shelfAbort.abort();
      window.clearTimeout(state.shelfTimer);
      state.shelfTimer = null;
      state.shelfSeq += 1;
      state.shelfAbort = null;
      state.shelfRequest = null;

      state.imgUrl = url;
      state.img = img;
      state.shelfFile = file;
      state.lines = [];
      state.active = -1;
      state.hover = null;
      state.result = null;
      state.resultKey = null;
      state.lastError = null;
      state.selectedShelf = 0;
      state.manualWidths = [];
      state.widthError = '';
      state.view = null;

      // Пропорции сцены — по фото (высота дополнительно ограничена в CSS).
      dom.canvasStage.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
      dom.canvasStage.setAttribute('data-empty', 'false');
      dom.shelfFileMeta.hidden = false;
      dom.shelfFileMeta.textContent = `Фото: ${file.name} · ${img.naturalWidth}×${img.naturalHeight} px · ${formatBytes(file.size)}`;
      dom.shelfDropTitle.textContent = 'Заменить фото полки';

      renderAll();
      resizeCanvas();
      window.requestAnimationFrame(resizeCanvas);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      toast('Не удалось открыть изображение. Поддерживаются JPG, PNG и WEBP.');
    };
    img.src = url;
  }

  function loadBookFile(file) {
    const problem = validateImageFile(file);
    if (problem) {
      toast(problem);
      return;
    }
    // Сначала декодируем фото для канваса разметки; состояние и запрос меняем
    // только после успешной загрузки — как и для фото полки.
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      // Новое фото — сбрасываем поворот, ручную правку толщины и прошлые запросы.
      state.bookRotateSeq += 1;
      if (state.bookAbort) state.bookAbort.abort();
      if (state.bookOriginalUrl) URL.revokeObjectURL(state.bookOriginalUrl);
      if (state.bookRotatedUrl) URL.revokeObjectURL(state.bookRotatedUrl);
      state.bookOriginalUrl = url;
      state.bookOriginalImg = img;
      state.bookOriginalFile = file;
      state.bookRotatedUrl = null;
      state.bookRotation = 0;
      state.bookRotating = false;
      state.bookSelected = null;
      state.bookOverrides = {};
      state.bookExtras = [];
      state.bookDeleted = [];
      state.book = null;
      cancelBookPicking();
      bookPress = null;
      state.bookEditOpen = false;
      state.bookImg = img;
      state.bookFile = file;
      state.bookError = null;
      resetBookEditHint();
      setBookStageRatio(img);
      dom.bookDropTitle.textContent = 'Заменить фото корешка';
      requestBook();
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      toast('Не удалось открыть изображение. Поддерживаются JPG, PNG и WEBP.');
    };
    img.src = url;
  }

  function bindDropzone(zone, input, onFile) {
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        input.click();
      }
    });
    input.addEventListener('change', () => {
      const file = input.files && input.files[0];
      input.value = ''; // чтобы можно было выбрать тот же файл повторно
      if (file) onFile(file);
    });

    let depth = 0;
    zone.addEventListener('dragenter', (event) => {
      event.preventDefault();
      depth += 1;
      zone.classList.add('is-dragover');
    });
    zone.addEventListener('dragover', (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
      zone.classList.add('is-dragover');
    });
    zone.addEventListener('dragleave', () => {
      depth = Math.max(0, depth - 1);
      if (depth === 0) zone.classList.remove('is-dragover');
    });
    zone.addEventListener('drop', (event) => {
      event.preventDefault();
      depth = 0;
      zone.classList.remove('is-dragover');
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) onFile(file);
    });
  }

  // ------------------------------------------------------------------ //
  // Отрисовка состояния (без канваса)
  // ------------------------------------------------------------------ //

  let toastTimer = 0;
  function toast(message) {
    dom.toast.textContent = message;
    dom.toast.hidden = false;
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      dom.toast.hidden = true;
    }, 4200);
  }

  function renderControls() {
    const complete = completeLines();
    const pending = !!(state.shelfRequest && state.shelfRequest.key === currentKey());

    dom.btnResetLine.disabled = !state.img || state.lines.length === 0;
    dom.btnAddShelf.disabled = !state.img;
    dom.btnCalc.disabled = !state.img || complete.length === 0 || pending;
    dom.btnCalc.classList.toggle('is-busy', pending);
    dom.btnCalcText.textContent = pending ? 'Считаем…' : 'Рассчитать';
    dom.canvasBusy.hidden = !pending;
    dom.lineHint.textContent = state.hintOverride || baseHint();
    updateCalibrationLabels();
    updateCardSummaries();
  }

  // ------------------------------------------------------------------ //
  // Сворачиваемые блоки и краткие сводки в заголовках
  // ------------------------------------------------------------------ //

  const CARDS_KEY = 'bookshelf.cards';

  function readCardPrefs() {
    try {
      const raw = localStorage.getItem(CARDS_KEY);
      const parsed = raw ? JSON.parse(raw) : null;
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (err) {
      return {};
    }
  }

  function setCardCollapsed(toggle, collapsed, persist) {
    const body = document.getElementById(toggle.getAttribute('aria-controls'));
    if (!body) return;
    const card = toggle.closest('.card');
    const title = card && card.querySelector('h2') ? card.querySelector('h2').textContent : '';
    body.hidden = collapsed;
    toggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    toggle.setAttribute('aria-label', `${collapsed ? 'Развернуть' : 'Свернуть'} блок «${title}»`);
    toggle.title = collapsed ? 'Развернуть блок' : 'Свернуть блок';
    if (card) card.classList.toggle('is-collapsed', collapsed);
    if (!collapsed) {
      window.requestAnimationFrame(() => {
        resizeCanvas();
        resizeBookCanvas();
        scheduleDraw();
      });
    }
    if (persist) {
      const prefs = readCardPrefs();
      prefs[toggle.id] = collapsed;
      try {
        localStorage.setItem(CARDS_KEY, JSON.stringify(prefs));
      } catch (err) {
        /* приватный режим — состояние блоков не запомнится */
      }
    }
  }

  function initCards() {
    const prefs = readCardPrefs();
    document.querySelectorAll('.card-toggle').forEach((toggle) => {
      if (prefs[toggle.id] === true) setCardCollapsed(toggle, true, false);
      toggle.addEventListener('click', () => {
        const expanded = toggle.getAttribute('aria-expanded') !== 'false';
        setCardCollapsed(toggle, expanded, true);
      });
    });
  }

  function updateCardSummaries() {
    const img = state.img;
    dom.shelfUploadSummary.textContent = state.shelfFile && img
      ? `${img.naturalWidth}×${img.naturalHeight}`
      : '';
    const complete = completeLines();
    dom.canvasSummary.textContent = img
      ? (complete.length ? `Линий: ${complete.length}` : 'Линия не задана')
      : '';

    const fresh = freshShelf();
    const pending = !!(state.shelfRequest && state.shelfRequest.key === currentKey());
    dom.resultsSummary.textContent = fresh
      ? `Свободно ${fmtCm(fresh.shelf.free_cm)} см`
      : (pending ? 'Считаем…' : '');

    const ready = !!state.book && !state.bookBusy && !state.bookError;
    if (ready) {
      const idx = selectedBookIndex();
      const thickness = effectiveBookThickness(idx);
      const prefix = bookIsMultiple() ? `Кн. ${idx} · ` : '';
      dom.newBookSummary.textContent = thickness != null ? `${prefix}${fmtCm(thickness)} см` : '';
    } else {
      dom.newBookSummary.textContent = state.bookBusy || state.bookRotating ? 'Измеряем…' : '';
    }
  }

  function setVerdict(container, kind, title, detail) {
    container.classList.remove('verdict--idle', 'verdict--fit', 'verdict--nofit');
    container.classList.add(`verdict--${kind}`);
    const titleEl = container.querySelector('.verdict-title');
    const detailEl = container.querySelector('.verdict-detail');
    if (titleEl) titleEl.textContent = title;
    if (detailEl) detailEl.textContent = detail;
  }

  /** Корешки, найденные моделью в ответе /predict_book (для старых ответов без books — один основной). */
  function serverBooks(payload) {
    if (!payload) return [];
    if (Array.isArray(payload.books) && payload.books.length) return payload.books;
    return payload.book ? [payload.book] : [];
  }

  /** Все корешки на фото новой книги: найденные моделью (кроме удалённых) + добавленные вручную. */
  function bookList() {
    if (!state.book) return [];
    const hidden = new Set(state.bookDeleted);
    return serverBooks(state.book)
      .filter((item) => !hidden.has(item.index))
      .concat(state.bookExtras)
      .sort((a, b) => Number(a.index) - Number(b.index));
  }

  /** После нового ответа сервера развести индексы ручных книг с найденными моделью. */
  function reconcileBookExtras() {
    if (!state.bookExtras.length) return;
    const used = new Set(serverBooks(state.book).map((item) => item.index));
    let next = Math.max(
      0,
      ...Array.from(used),
      ...state.bookExtras.map((item) => Number(item.index) || 0)
    ) + 1;
    for (const extra of state.bookExtras) {
      if (!used.has(extra.index)) {
        used.add(extra.index);
        continue;
      }
      const oldIndex = extra.index;
      const newIndex = next++;
      const override = state.bookOverrides[String(oldIndex)];
      if (override) {
        state.bookOverrides[String(newIndex)] = override;
        delete state.bookOverrides[String(oldIndex)];
      }
      if (state.bookSelected === oldIndex) state.bookSelected = newIndex;
      extra.index = newIndex;
      used.add(newIndex);
    }
  }

  function nextBookIndex() {
    let max = 0;
    // Учитываем и удалённые книги модели, чтобы новая ручная книга не заняла их номер.
    for (const item of serverBooks(state.book)) max = Math.max(max, Number(item.index) || 0);
    for (const item of state.bookExtras) max = Math.max(max, Number(item.index) || 0);
    for (const key of Object.keys(state.bookOverrides)) max = Math.max(max, Number(key) || 0);
    return max + 1;
  }

  /** Удалить добавленную книгу, для которой ещё не отмечены две точки (отмена добавления). */
  function removePendingExtra() {
    const pending = state.bookExtras.filter((item) => !bookThicknessIsManual(item.index));
    if (!pending.length) return false;
    const indexes = new Set(pending.map((item) => item.index));
    state.bookExtras = state.bookExtras.filter((item) => !indexes.has(item.index));
    for (const index of indexes) delete state.bookOverrides[String(index)];
    if (indexes.has(state.bookSelected)) {
      const first = bookList()[0];
      state.bookSelected = first ? first.index : null;
    }
    return true;
  }

  function bookByIndex(index) {
    return bookList().find((item) => item.index === index) || null;
  }

  function selectedBook() {
    return bookByIndex(state.bookSelected) || bookList()[0] || null;
  }

  function selectedBookIndex() {
    const book = selectedBook();
    return book ? book.index : null;
  }

  function bookOverride(index) {
    if (index == null) return null;
    return state.bookOverrides[String(index)] || null;
  }

  function setBookOverride(index, patch) {
    if (index == null) return;
    const key = String(index);
    const previous = state.bookOverrides[key] || { thickness: null, points: null };
    state.bookOverrides[key] = Object.assign({}, previous, patch || {});
  }

  /** Авто-оценка модели для указанного (по умолчанию выбранного) корешка. */
  function autoBookThickness(index) {
    const idx = index != null ? index : selectedBookIndex();
    if (idx == null) return null;
    const book = bookByIndex(idx);
    if (book && book.extra) return null;
    if (book && book.thickness_cm != null && Number.isFinite(Number(book.thickness_cm))) {
      return round2(book.thickness_cm);
    }
    if (state.book && state.book.thickness_cm != null && Number.isFinite(Number(state.book.thickness_cm))) {
      return round2(state.book.thickness_cm);
    }
    return null;
  }

  /** Толщина корешка, которая участвует в расчёте: ручная или авто от модели. */
  function effectiveBookThickness(index) {
    const idx = index != null ? index : selectedBookIndex();
    if (idx == null) return null;
    const override = bookOverride(idx);
    if (override && override.thickness != null) return round2(override.thickness);
    return autoBookThickness(idx);
  }

  function bookThicknessIsManual(index) {
    const idx = index != null ? index : selectedBookIndex();
    const override = bookOverride(idx);
    return !!(override && override.thickness != null);
  }

  function selectedBookPoints() {
    const idx = selectedBookIndex();
    const override = bookOverride(idx);
    return override && override.points ? override.points : null;
  }

  function bookIsMultiple() {
    return bookList().length > 1;
  }

  /** Вердикт для книги по конкретной полке (округление до 0,01 см — как на сервере). */
  function computeVerdict(shelf, shelfIndex, bookIndex) {
    const idx = bookIndex != null ? bookIndex : selectedBookIndex();
    const thickness = effectiveBookThickness(idx);
    if (thickness == null) return null;
    const free = round2(Math.max(0, shelf.free_cm));
    const fits = thickness <= free;
    return {
      fits,
      thickness,
      free,
      shelfIndex,
      bookIndex: idx,
      manual: bookThicknessIsManual(idx),
      shortage: fits ? 0 : round2(thickness - free),
    };
  }

  /** Суммарная толщина всех оставшихся книг (с учётом ручных правок, без удалённых). */
  function bookTotals() {
    const books = bookList();
    if (!books.length) return { count: 0, total: null, missing: 0, manual: false };
    let total = 0;
    let missing = 0;
    let manual = false;
    for (const book of books) {
      const thickness = effectiveBookThickness(book.index);
      if (thickness == null) {
        missing += 1;
        continue;
      }
      total += thickness;
      if (bookThicknessIsManual(book.index)) manual = true;
    }
    return {
      count: books.length,
      total: missing ? null : round2(total),
      missing,
      manual,
    };
  }

  /** Общий вердикт: поместятся ли все оставшиеся книги вместе на выбранной полке. */
  function computeAllVerdict(shelf, shelfIndex) {
    const info = bookTotals();
    if (!info.count || info.total == null) return null;
    const free = round2(Math.max(0, shelf.free_cm));
    const fits = info.total <= free;
    return {
      fits,
      total: info.total,
      free,
      count: info.count,
      shelfIndex,
      manual: info.manual,
      shortage: fits ? 0 : round2(info.total - free),
    };
  }

  function manualSuffix(v) {
    return v.manual ? ' (толщина вручную)' : '';
  }

  function renderFitBanner(shelf, shelfIndex) {
    if (!state.result) return;
    const books = bookList();
    if (!books.length) {
      setVerdict(
        dom.fitBanner,
        'idle',
        'Проверка новых книг',
        'Добавьте книгу в блоке «Новая книга» — проверим, поместится ли она на выбранной полке.'
      );
      return;
    }
    // Если книг несколько, главный баннер показывает общий вердикт по сумме толщин.
    if (books.length > 1) {
      const all = computeAllVerdict(shelf, shelfIndex);
      if (!all) {
        const waitingPoints = !!state.bookPointMode && !!state.book;
        setVerdict(
          dom.fitBanner,
          'idle',
          'Проверка новых книг',
          waitingPoints
            ? 'Отметьте две точки на фото новой книги — общий вердикт появится сразу после замера.'
            : 'Уточните толщину всех книг в блоке «Новая книга» — и здесь появится общий вердикт.'
        );
        return;
      }
      const manualNote = all.manual ? ' (с учётом ручных значений)' : '';
      if (all.fits) {
        setVerdict(
          dom.fitBanner,
          'fit',
          `Все книги (${all.count} шт.) поместятся`,
          `Суммарная толщина ${fmtCm(all.total)} см${manualNote} ≤ ${fmtCm(all.free)} см свободного места на полке ${shelfIndex + 1}.`
        );
      } else {
        setVerdict(
          dom.fitBanner,
          'nofit',
          `Все книги (${all.count} шт.) не поместятся`,
          `Суммарная толщина ${fmtCm(all.total)} см${manualNote} больше свободного места (${fmtCm(all.free)} см) на полке ${shelfIndex + 1}. Не хватает ${fmtCm(all.shortage)} см.`
        );
      }
      return;
    }
    const v = computeVerdict(shelf, shelfIndex);
    if (!v) {
      const waitingPoints = !!state.bookPointMode && !!state.book;
      setVerdict(
        dom.fitBanner,
        'idle',
        'Проверка новой книги',
        waitingPoints
          ? 'Отметьте две точки на фото новой книги — вердикт появится сразу после замера.'
          : 'Уточните толщину книги в блоке «Новая книга» — вердикт появится сразу.'
      );
      return;
    }
    const prefix = bookIsMultiple() ? `Книга ${v.bookIndex}: ` : '';
    if (v.fits) {
      setVerdict(
        dom.fitBanner,
        'fit',
        bookIsMultiple() ? `Книга ${v.bookIndex} поместится` : 'Поместится',
        `${prefix}толщина ${fmtCm(v.thickness)} см${manualSuffix(v)} ≤ ${fmtCm(v.free)} см свободного места на полке ${shelfIndex + 1}.`
      );
    } else {
      setVerdict(
        dom.fitBanner,
        'nofit',
        bookIsMultiple() ? `Книга ${v.bookIndex} не поместится` : 'Не поместится',
        `${prefix}толщина ${fmtCm(v.thickness)} см${manualSuffix(v)} больше свободного места (${fmtCm(v.free)} см) на полке ${shelfIndex + 1}. Не хватает ${fmtCm(v.shortage)} см.`
      );
    }
  }

  function renderWarnings(container, warnings) {
    if (!warnings || !warnings.length) {
      container.hidden = true;
      container.replaceChildren();
      return;
    }
    container.hidden = false;
    const items = warnings.map((warning) => {
      const box = el('div', 'warning');
      box.setAttribute('role', 'note');
      box.appendChild(el('span', null, warning.message));
      return box;
    });
    container.replaceChildren(...items);
  }

  function renderTabs(shelves) {
    if (shelves.length <= 1) {
      dom.shelfTabs.hidden = true;
      dom.shelfTabs.replaceChildren();
      return;
    }
    dom.shelfTabs.hidden = false;
    const tabs = shelves.map((shelf, index) => {
      const selected = index === state.selectedShelf;
      const tab = el('button', 'tab', `Полка ${index + 1}`);
      tab.type = 'button';
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-selected', selected ? 'true' : 'false');
      tab.tabIndex = selected ? 0 : -1;
      tab.dataset.index = String(index);
      return tab;
    });
    dom.shelfTabs.replaceChildren(...tabs);
  }

  function describeReference(reference, tolerancePx) {
    const band = `Полоса захвата книг: ±${fmt0(tolerancePx)} px от линии.`;
    if (reference.found) {
      return `Лист A4: рамка ${fmt0(reference.width_px)} px ≈ ${fmtCm(reference.known_cm)} см · уверенность ${Math.round(reference.confidence * 100)}% · масштаб ${fmt2(reference.px_per_cm)} px/см. ${band}`;
    }
    return `Лист A4 не найден — масштаб ${fmt2(reference.px_per_cm)} px/см. ${band}`;
  }

  const SHELF_WIDTH_HINT = 'От 0,5 до 1000 см. Свободно = длина − занято.';

  function shelfWidthHintText(shelf) {
    if (state.widthError) return state.widthError;
    if (shelf && shelf.width_source === 'manual') {
      const scale = Number(state.result && state.result.reference_px_per_cm);
      const auto = Number.isFinite(scale) && scale > 0 ? round2(shelf.width_px / scale) : null;
      return auto != null
        ? `Длина вручную: ${fmtCm(shelf.width_cm)} см (авто по фото ≈ ${fmtCm(auto)} см).`
        : `Длина вручную: ${fmtCm(shelf.width_cm)} см.`;
    }
    return SHELF_WIDTH_HINT;
  }

  function renderShelfWidth(shelf) {
    const manual = shelf.width_source === 'manual';
    const manualValue = state.manualWidths[shelf.index];
    if (document.activeElement !== dom.manualShelfWidth) {
      dom.manualShelfWidth.value = manual && manualValue != null ? String(manualValue) : '';
    }
    dom.manualShelfWidth.removeAttribute('aria-invalid');
    dom.statWidthFlag.hidden = !manual;
    dom.shelfWidthCurrent.textContent = `${manual ? 'вручную' : 'авто'} · ${fmtCm(shelf.width_cm)} см`;
    dom.btnAutoShelfWidth.hidden = !manual;
    dom.shelfWidthHint.classList.toggle('is-error', !!state.widthError);
    dom.shelfWidthHint.textContent = state.widthError || shelfWidthHintText(shelf);
  }

  function resetShelfWidthError() {
    state.widthError = '';
    dom.manualShelfWidth.removeAttribute('aria-invalid');
    dom.shelfWidthHint.classList.remove('is-error');
    dom.shelfWidthHint.textContent = SHELF_WIDTH_HINT;
  }

  function applyManualShelfWidth() {
    const fresh = freshShelf();
    if (!fresh) return;
    const value = parseNumberInput(dom.manualShelfWidth.value);
    const valid = value !== null && !Number.isNaN(value) && value >= 0.5 && value <= 1000;
    if (!valid) {
      state.widthError = value !== null && !Number.isNaN(value)
        ? 'Длина полки должна быть от 0,5 до 1000 см.'
        : 'Введите длину полки числом, например 80.';
      dom.manualShelfWidth.setAttribute('aria-invalid', 'true');
      dom.shelfWidthHint.classList.add('is-error');
      dom.shelfWidthHint.textContent = state.widthError;
      dom.manualShelfWidth.focus();
      return;
    }
    state.widthError = '';
    dom.manualShelfWidth.removeAttribute('aria-invalid');
    dom.shelfWidthHint.classList.remove('is-error');
    state.manualWidths[fresh.idx] = round2(value);
    requestShelf();
  }

  function clearManualShelfWidth() {
    const fresh = freshShelf();
    if (!fresh) return;
    state.widthError = '';
    dom.manualShelfWidth.removeAttribute('aria-invalid');
    dom.shelfWidthHint.classList.remove('is-error');
    state.manualWidths[fresh.idx] = null;
    requestShelf();
  }

  function renderResults() {
    const hasImage = !!state.img;
    const lines = completeLines();
    const hasLines = lines.length > 0;
    const key = currentKey();
    const fresh = !!(state.result && state.resultKey === key);
    const pending = !!(state.shelfRequest && state.shelfRequest.key === key);
    const error = state.lastError && state.lastError.key === key ? state.lastError : null;

    const showIdle = !hasImage || !hasLines;
    const showError = hasImage && hasLines && !fresh && !!error && !pending;
    const showLoading = hasImage && hasLines && !fresh && !showError;
    const showBody = hasImage && hasLines && fresh;

    dom.resultsIdle.hidden = !showIdle;
    dom.resultsLoading.hidden = !showLoading;
    dom.resultsError.hidden = !showError;
    dom.resultsBody.hidden = !showBody;
    dom.scaleBadge.hidden = !showBody;
    dom.scaleLine.hidden = !showBody;
    dom.resultWarnings.hidden = !showBody;
    if (!showBody) dom.resultWarnings.replaceChildren();

    if (showError) {
      dom.resultsErrorText.textContent = error.message;
    }

    if (!showBody) {
      dom.shelfTabs.hidden = true;
      dom.shelfTabs.replaceChildren();
      dom.statWidthFlag.hidden = true;
      return;
    }

    const freshData = freshShelf();
    if (!freshData) return;
    state.selectedShelf = freshData.idx;
    const { result, shelf, idx, shelves } = freshData;

    dom.scaleBadge.hidden = false;
    dom.scaleBadge.textContent = `${fmt2(result.reference_px_per_cm)} px/см`;
    renderTabs(shelves);
    dom.scaleLine.hidden = false;
    dom.scaleLine.textContent = describeReference(result.reference, result.tolerance_px);
    renderWarnings(dom.resultWarnings, result.warnings);

    dom.statWidth.textContent = fmtCm(shelf.width_cm);
    dom.statOccupied.textContent = fmtCm(shelf.occupied_cm);
    dom.statFree.textContent = fmtCm(shelf.free_cm);
    const thickness = effectiveBookThickness();
    dom.statBook.textContent = thickness != null ? fmtCm(thickness) : '—';
    if (dom.statBook.parentElement) {
      dom.statBook.parentElement.classList.toggle('is-empty', thickness == null);
    }
    renderShelfWidth(shelf);

    renderFitBanner(shelf, idx);

    // Корешки выбранной полки
    dom.bookCount.textContent = String(shelf.book_count);
    if (shelf.books.length) {
      const chips = shelf.books.map((book) => {
        const chip = el('span', 'chip');
        chip.title = `Корешок ${book.index}: толщина ${fmtCm(book.thickness_cm)} см, уверенность ${Math.round(book.confidence * 100)}%`;
        chip.appendChild(el('span', 'chip-num', String(book.index)));
        chip.appendChild(document.createTextNode(`${fmtCm(book.thickness_cm)} см`));
        return chip;
      });
      dom.bookChips.replaceChildren(...chips);
    } else {
      dom.bookChips.replaceChildren(el('span', 'muted-note', 'На этой полке корешки не найдены.'));
    }

    dom.adviceList.replaceChildren(
      ...result.advice.map((text) => el('li', null, text))
    );
  }

  /** Поворот хранится по часовой стрелке (0/90/180/270), а подпись — «как повернули». */
  function rotationText(rotation) {
    if (rotation === 90) return 'на 90° по часовой стрелке';
    if (rotation === 180) return 'на 180°';
    if (rotation === 270) return 'на 90° против часовой стрелки';
    return 'без поворота';
  }

  function updateBookRotateNote() {
    if (!state.bookOriginalImg) {
      dom.bookRotateNote.textContent = 'Фото сделано боком? После загрузки поверните снимок, чтобы корешок встал вертикально, — толщина пересчитается.';
      return;
    }
    if (state.bookRotating || state.bookBusy) {
      dom.bookRotateNote.textContent = state.bookRotation
        ? `Поворот фото ${rotationText(state.bookRotation)} — пересчитываем толщину…`
        : 'Измеряем корешок на фото…';
      return;
    }
    dom.bookRotateNote.textContent = state.bookRotation
      ? `Фото повёрнуто ${rotationText(state.bookRotation)}. Толщина посчитана по повёрнутому снимку; можно повернуть ещё раз или вернуть к 0°.`
      : 'Фото сделано боком? Поверните снимок на 90°, чтобы корешок встал вертикально, — толщина пересчитается.';
  }

  function updateBookFileMeta() {
    const file = state.bookOriginalFile;
    const img = state.bookImg;
    if (!file || !img) {
      dom.bookFileMeta.hidden = true;
      return;
    }
    const bytes = state.bookRotatedUrl && state.bookFile ? state.bookFile.size : file.size;
    const rot = state.bookRotation ? ` · поворот ${rotationText(state.bookRotation)}` : '';
    dom.bookFileMeta.hidden = false;
    dom.bookFileMeta.textContent = `Фото: ${file.name} · ${img.naturalWidth}×${img.naturalHeight} px · ${formatBytes(bytes)}${rot}`;
  }

  /** Иконка корзины для кнопки удаления книги в списке. */
  function createTrashIcon() {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', 'btn-icon');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '18');
    svg.setAttribute('height', '18');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('focusable', 'false');
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', 'M4 7h16M9.5 7V4.5h5V7M6.5 7l.8 12.5h9.4L17.5 7M10 11v5M14 11v5');
    svg.appendChild(path);
    return svg;
  }

  /** Список «Книга 1/2…» с толщиной, вердиктом и кнопкой удаления. */
  function renderBookList(freshData) {
    const books = bookList();
    const multiple = books.length > 1;
    dom.bookListWrap.hidden = !multiple;
    if (!multiple) {
      dom.bookList.replaceChildren();
      return;
    }
    const selectedIdx = selectedBookIndex();
    const rows = books.map((item) => {
      const index = item.index;
      const manual = bookThicknessIsManual(index);
      const thickness = effectiveBookThickness(index);
      const row = el('div', 'book-item-row');

      const button = el('button', 'book-item');
      button.type = 'button';
      button.dataset.bookIndex = String(index);
      button.setAttribute('aria-pressed', index === selectedIdx ? 'true' : 'false');
      button.appendChild(el('span', 'book-item-name', `Книга ${index}`));
      const value = el('span', 'book-item-value');
      value.appendChild(document.createTextNode(thickness != null ? `${fmtCm(thickness)} см` : '—'));
      if (manual) value.appendChild(el('span', 'book-item-manual', 'вручную'));
      button.appendChild(value);

      const verdict = el('span', 'book-item-verdict');
      if (freshData) {
        const v = computeVerdict(freshData.shelf, freshData.idx, index);
        if (v && v.fits) {
          verdict.classList.add('book-item-verdict--fit');
          verdict.textContent = 'Поместится';
        } else if (v) {
          verdict.classList.add('book-item-verdict--nofit');
          verdict.textContent = `Не поместится · не хватает ${fmtCm(v.shortage)} см`;
        } else {
          verdict.classList.add('book-item-verdict--idle');
          verdict.textContent = item.extra ? 'Отметьте две точки на фото' : 'Толщина не задана';
        }
      } else {
        verdict.classList.add('book-item-verdict--idle');
        verdict.textContent = 'Нет полки для проверки';
      }
      button.appendChild(verdict);
      row.appendChild(button);

      const remove = el('button', 'book-item-delete');
      remove.type = 'button';
      remove.dataset.deleteBook = String(index);
      remove.title = `Удалить книгу ${index}`;
      remove.setAttribute('aria-label', `Удалить книгу ${index}`);
      remove.appendChild(createTrashIcon());
      row.appendChild(remove);
      return row;
    });
    dom.bookList.replaceChildren(...rows);
  }

  /** Блок «Все книги вместе»: суммарная толщина и общий вердикт по выбранной полке. */
  function renderBookTotal(freshData) {
    const info = bookTotals();
    const multiple = info.count > 1;
    dom.bookTotal.hidden = !multiple;
    dom.bookTotal.classList.remove('book-total--idle', 'book-total--fit', 'book-total--nofit');
    if (!multiple) return;

    dom.bookTotalLabel.textContent = `Все книги вместе · ${info.count} шт.`;
    const isEmpty = info.total == null;
    dom.bookTotalThickness.textContent = isEmpty ? '—' : fmtCm(info.total);
    if (dom.bookTotalThickness.parentElement) {
      dom.bookTotalThickness.parentElement.classList.toggle('is-empty', isEmpty);
    }
    if (isEmpty) {
      dom.bookTotal.classList.add('book-total--idle');
      dom.bookTotalVerdict.textContent = 'Есть книга без толщины — отметьте две точки на фото или введите число.';
      return;
    }
    if (!freshData) {
      dom.bookTotal.classList.add('book-total--idle');
      dom.bookTotalVerdict.textContent = 'Разметьте полку на фото — проверим, поместятся ли все книги вместе.';
      return;
    }
    const v = computeAllVerdict(freshData.shelf, freshData.idx);
    if (!v) {
      dom.bookTotal.classList.add('book-total--idle');
      dom.bookTotalVerdict.textContent = 'Уточните толщину всех книг — и здесь появится общий вердикт.';
      return;
    }
    const manualNote = v.manual ? ' Учтены ручные значения толщины.' : '';
    if (v.fits) {
      dom.bookTotal.classList.add('book-total--fit');
      dom.bookTotalVerdict.textContent = `Все книги (${v.count} шт.) поместятся: суммарная толщина ${fmtCm(v.total)} см ≤ ${fmtCm(v.free)} см свободно.${manualNote}`;
    } else {
      dom.bookTotal.classList.add('book-total--nofit');
      dom.bookTotalVerdict.textContent = `Все книги (${v.count} шт.) не поместятся: суммарная толщина ${fmtCm(v.total)} см больше ${fmtCm(v.free)} см — не хватает ${fmtCm(v.shortage)} см.${manualNote}`;
    }
  }

  function renderBook() {
    const busy = state.bookBusy;
    const error = state.bookError;
    const book = state.book;
    const img = state.bookImg;
    const ready = !busy && !error && !!book;

    dom.bookIdle.hidden = !(!busy && !img && !error && !book);
    dom.bookLoading.hidden = !(busy && !img);
    dom.bookError.hidden = !(!busy && !!error);
    dom.bookErrorText.textContent = error || '';
    dom.bookResult.hidden = !ready;

    // Превью живёт и во время повторного расчёта после поворота: фото остаётся
    // на экране, а поверх него показывается индикатор «Измеряем…».
    dom.bookStage.hidden = !img;
    dom.bookStage.setAttribute('data-empty', img ? 'false' : 'true');
    dom.bookBusy.hidden = !(busy || state.bookRotating);
    dom.bookBusyLabel.textContent = state.bookRotating ? 'Поворачиваем…' : 'Измеряем…';
    updateBookPickUI(ready);

    const canRotate = !!state.bookOriginalImg && !busy && !state.bookRotating;
    dom.bookRotateLeft.disabled = !canRotate;
    dom.bookRotateRight.disabled = !canRotate;
    updateBookRotateNote();
    updateBookFileMeta();

    if (img) {
      resizeBookCanvas();
      window.requestAnimationFrame(resizeBookCanvas);
    }
    if (!ready) {
      dom.bookListWrap.hidden = true;
      dom.bookList.replaceChildren();
      dom.bookTotal.hidden = true;
      updateCardSummaries();
      return;
    }

    const books = bookList();
    if (!bookByIndex(state.bookSelected)) {
      state.bookSelected = books.length ? books[0].index : null;
    }
    const selected = selectedBook();
    const selectedIdx = selectedBookIndex();
    const multiple = books.length > 1;
    const manual = bookThicknessIsManual(selectedIdx);
    const thickness = effectiveBookThickness(selectedIdx);
    const auto = autoBookThickness(selectedIdx);
    const isExtra = !!(selected && selected.extra);
    const override = bookOverride(selectedIdx);
    const hasPoints = !!(override && override.points);
    dom.bookNumberLabel.textContent = !selected
      ? 'Книга не выбрана'
      : (multiple ? `Толщина корешка · Книга ${selected.index}` : 'Толщина корешка');
    dom.bookThickness.textContent = thickness != null ? fmtCm(thickness) : '—';
    dom.bookManualBadge.hidden = !manual;
    dom.bookManualNote.hidden = !manual;
    dom.bookManualNote.textContent = manual
      ? (auto != null
          ? `Авто-оценка модели: ${fmtCm(auto)} см. В расчёте и вердикте используется ручное значение ${fmtCm(thickness)} см.`
          : `Толщина задана вручную${hasPoints ? ' по двум точкам на фото' : ''}: ${fmtCm(thickness)} см.`)
      : '';
    dom.btnAutoThickness.hidden = !manual || isExtra;
    dom.bookEditActions.hidden = !selected || state.bookEditOpen || state.bookAddMode;
    dom.btnEditThickness.disabled = !selected;
    dom.btnDeleteBook.disabled = !selected || busy || state.bookRotating;
    dom.btnEditThicknessText.textContent = manual ? 'Изменить толщину вручную' : 'Уточнить толщину вручную';
    dom.btnEditThickness.setAttribute('aria-expanded', state.bookEditOpen ? 'true' : 'false');
    dom.bookEditForm.hidden = !state.bookEditOpen || !selected;

    const ref = book.reference;
    const refText = ref.found
      ? `лист A4 ${fmtCm(ref.known_cm)} см, уверенность ${Math.round(ref.confidence * 100)}%`
      : 'A4 не найден';
    if (selected) {
      let selectedConf = null;
      if (!isExtra && selected.confidence != null && Number.isFinite(Number(selected.confidence))) {
        selectedConf = Math.round(Number(selected.confidence) * 100);
      } else if (!isExtra && book.book && book.book.confidence != null && Number.isFinite(Number(book.book.confidence))) {
        selectedConf = Math.round(Number(book.book.confidence) * 100);
      }
      const confText = selectedConf != null ? ` · уверенность ${selectedConf}%` : '';
      const bookNote = multiple ? `Книга ${selected.index}: ` : '';
      const autoNote = manual ? ` Толщина вручную: ${fmtCm(thickness)} см.` : '';
      dom.bookSummary.textContent = `${bookNote}масштаб ${fmt2(book.reference_px_per_cm)} px/см (${refText})${confText}.${autoNote}`;
    } else {
      dom.bookSummary.textContent = 'Все найденные книги удалены — добавьте книгу вручную или загрузите другое фото.';
    }

    renderWarnings(dom.bookWarnings, book.warnings);
    // Совет API о толщине относится к основному корешку; показываем значение
    // выбранной книги, чтобы список советов не противоречил числу выше.
    const advice = book.advice.map((text) => {
      if (/^Толщина выбранного корешка/i.test(text)) {
        if (!selected) return null;
        const label = multiple ? `Книга ${selected.index}` : 'Выбранный корешок';
        if (manual) {
          const autoText = auto != null ? ` (авто-оценка модели: ${fmtCm(auto)} см)` : '';
          return `${label}: толщина вручную ${fmtCm(thickness)} см${autoText}.`;
        }
        if (auto != null) return `${label}: толщина ${fmtCm(auto)} см.`;
        return `${label}: толщина не задана — отметьте две точки на фото или введите число.`;
      }
      return text;
    }).filter(Boolean);
    dom.bookAdvice.replaceChildren(...advice.map((text) => el('li', null, text)));

    const freshData = freshShelf();
    renderBookList(freshData);
    renderBookTotal(freshData);
    updateCardSummaries();
    if (!selected) {
      setVerdict(
        dom.bookVerdict,
        'idle',
        'Проверка по полке',
        'Все найденные книги удалены — добавьте книгу или загрузите другое фото.'
      );
      return;
    }
    if (!freshData) {
      setVerdict(
        dom.bookVerdict,
        'idle',
        'Проверка по полке',
        'Разметьте полку на фото — и здесь появится вердикт, поместится ли книга.'
      );
      return;
    }
    const v = computeVerdict(freshData.shelf, freshData.idx, selectedIdx);
    if (!v) {
      setVerdict(
        dom.bookVerdict,
        'idle',
        'Проверка по полке',
        'Отметьте две точки на фото — вердикт появится сразу после замера.'
      );
      return;
    }
    const prefix = multiple && selected ? `Книга ${selected.index}: ` : '';
    if (v.fits) {
      setVerdict(
        dom.bookVerdict,
        'fit',
        multiple && selected
          ? `Книга ${selected.index} поместится на полке ${freshData.idx + 1}`
          : `Поместится на полке ${freshData.idx + 1}`,
        `${prefix}свободно ${fmtCm(v.free)} см ≥ толщина ${fmtCm(v.thickness)} см${manualSuffix(v)}.`
      );
    } else {
      setVerdict(
        dom.bookVerdict,
        'nofit',
        multiple && selected
          ? `Книга ${selected.index} не поместится на полке ${freshData.idx + 1}`
          : `Не поместится на полке ${freshData.idx + 1}`,
        `${prefix}свободно ${fmtCm(v.free)} см < толщина ${fmtCm(v.thickness)} см${manualSuffix(v)}. Не хватает ${fmtCm(v.shortage)} см — освободите место или выберите другую полку.`
      );
    }
  }

  // ------------------------------------------------------------------ //
  // Ручная правка толщины новой книги
  // ------------------------------------------------------------------ //

  function bookEditDefaultHint() {
    return 'От 0,01 до 100 см. Вердикт по полке пересчитается.';
  }

  function resetBookEditHint() {
    dom.bookThicknessInput.removeAttribute('aria-invalid');
    dom.bookEditHint.classList.remove('is-error');
    dom.bookEditHint.textContent = bookEditDefaultHint();
  }

  function openBookEdit() {
    if (!state.book || state.bookBusy || state.bookError) return;
    cancelBookPicking();
    const thickness = effectiveBookThickness();
    state.bookEditOpen = true;
    dom.bookThicknessInput.value = thickness != null ? String(thickness) : '';
    resetBookEditHint();
    renderBook();
    dom.bookThicknessInput.focus();
    dom.bookThicknessInput.select();
  }

  function closeBookEdit(options = {}) {
    if (!state.bookEditOpen && !state.bookPointMode) return;
    cancelBookPicking();
    state.bookEditOpen = false;
    resetBookEditHint();
    renderBook();
    scheduleDraw();
    if (options.refocus) dom.btnEditThickness.focus();
  }

  function applyManualThickness(event) {
    if (event) event.preventDefault();
    if (!state.book || state.bookBusy) return;
    const value = parseNumberInput(dom.bookThicknessInput.value);
    const valid = value !== null && !Number.isNaN(value) && value >= 0.01 && value <= 100;
    if (!valid) {
      dom.bookThicknessInput.setAttribute('aria-invalid', 'true');
      dom.bookEditHint.classList.add('is-error');
      dom.bookEditHint.textContent = value !== null && !Number.isNaN(value)
        ? 'Толщина должна быть от 0,01 до 100 см.'
        : 'Введите толщину числом, например 2,45.';
      dom.bookThicknessInput.focus();
      return;
    }
    const index = selectedBookIndex();
    if (index == null) return;
    const manual = round2(value);
    cancelBookPicking();
    setBookOverride(index, { thickness: manual, points: null });
    state.bookEditOpen = false;
    resetBookEditHint();
    renderAll();
    dom.btnEditThickness.focus();
    toast(`${bookIsMultiple() ? `Книга ${index}: ` : ''}толщина уточнена вручную: ${fmtCm(manual)} см.`);
  }

  function clearManualThickness() {
    const selected = selectedBook();
    if (selected && selected.extra) return; // у добавленной вручную книги нет авто-оценки модели
    const index = selectedBookIndex();
    const override = bookOverride(index);
    if (!override || (override.thickness == null && !override.points) || state.bookBusy) return;
    cancelBookPicking();
    setBookOverride(index, { thickness: null, points: null });
    state.bookEditOpen = false;
    resetBookEditHint();
    renderAll();
    dom.btnEditThickness.focus();
    const auto = autoBookThickness(index);
    const prefix = bookIsMultiple() && index != null ? `Книга ${index}: ` : '';
    toast(auto != null
      ? `${prefix}возвращена авто-оценка модели: ${fmtCm(auto)} см.`
      : 'Возвращена авто-оценка модели.');
  }

  // ------------------------------------------------------------------ //
  // Ручной замер толщины двумя точками на фото новой книги
  // ------------------------------------------------------------------ //

  /** Масштаб фото новой книги (px/см) — нужен, чтобы перевести расстояние между точками в см. */
  function bookScaleForPick() {
    const scale = state.book && Number(state.book.reference_px_per_cm);
    return Number.isFinite(scale) && scale > 0 ? scale : null;
  }

  /** Сбросить режим выбора точек и незавершённый замер (состояние, без перерисовки). */
  function cancelBookPicking() {
    state.bookPointMode = false;
    state.bookPointA = null;
    state.bookPointError = '';
    state.bookAddMode = false;
    bookPress = null;
    removePendingExtra();
  }

  function bookPickDefaultNote() {
    const scale = bookScaleForPick();
    const scaleText = scale ? ` Масштаб: ${fmt2(scale)} px/см.` : '';
    const selected = selectedBook();
    let prefix = '';
    if (selected) {
      if (selected.extra) prefix = `Книга ${selected.index} (новая): `;
      else if (bookIsMultiple()) prefix = `Книга ${selected.index}: `;
    }
    if (state.bookPointA) {
      return `${prefix}первая точка отмечена. Коснитесь второй границы корешка — толщина посчитается по расстоянию между точками.${scaleText}`;
    }
    return `${prefix}коснитесь двух точек на границах корешка (слева и справа) — по расстоянию между ними посчитается толщина.${scaleText}`;
  }

  function bookPickText() {
    if (!state.bookPointMode) return 'Отметить 2 точки на фото';
    return state.bookPointA ? 'Начать заново' : 'Отменить отметку на фото';
  }

  /** Синхронизировать подсказку под фото, кнопки и интерактивность канваса. */
  function updateBookPickUI(ready) {
    const canPick = !!ready && !!bookScaleForPick() && !state.bookBusy;
    const picking = canPick && state.bookPointMode;
    dom.bookStage.classList.toggle('is-picking', picking);
    const showNote = canPick && (state.bookPointMode || !!state.bookPointError);
    dom.bookPickNote.hidden = !showNote;
    dom.bookPickNote.classList.toggle('is-error', !!state.bookPointError);
    dom.bookPickNote.textContent = state.bookPointError || (showNote ? bookPickDefaultNote() : '');
    dom.btnPickThickness.disabled = !canPick;
    dom.btnPickThickness.setAttribute('aria-pressed', state.bookPointMode ? 'true' : 'false');
    dom.btnPickThicknessText.textContent = bookPickText();
    dom.btnAddBook.disabled = !canPick;
    dom.btnAddBook.setAttribute('aria-pressed', state.bookAddMode ? 'true' : 'false');
    dom.btnAddBookText.textContent = state.bookAddMode ? 'Отменить добавление' : 'Добавить и посчитать книгу';
  }

  /** Добавить к списку книгу, которую не нашла модель, и сразу перейти к выбору двух точек. */
  function onAddBookClick() {
    if (!state.book || state.bookBusy || state.bookError) return;
    if (state.bookAddMode) {
      cancelBookPicking();
      renderAll();
      dom.btnAddBook.focus();
      return;
    }
    if (!bookScaleForPick()) {
      toast('Не удалось определить масштаб по листу A4 — добавление книги недоступно.');
      return;
    }
    cancelBookPicking();
    state.bookEditOpen = false;
    resetBookEditHint();
    const index = nextBookIndex();
    state.bookExtras.push({ index, thickness_cm: null, confidence: null, extra: true });
    state.bookSelected = index;
    state.bookAddMode = true;
    state.bookPointMode = true;
    state.bookPointA = null;
    state.bookPointError = '';
    bookPress = null;
    renderAll();
    dom.btnAddBook.focus();
  }

  /** Включить/переключить/отменить режим выбора двух точек на фото. */
  function onPickThicknessClick() {
    if (!state.book || state.bookBusy) return;
    if (!bookScaleForPick()) {
      toast('Не удалось определить масштаб фото — введите толщину числом.');
      return;
    }
    if (!state.bookPointMode) {
      state.bookPointMode = true;
      state.bookPointA = null;
      state.bookPointError = '';
      bookPress = null;
    } else if (state.bookPointA) {
      // «Начать заново»: сбрасываем первую точку, но остаёмся в режиме выбора.
      state.bookPointA = null;
      state.bookPointError = '';
    } else {
      cancelBookPicking();
    }
    updateBookPickUI(true);
    scheduleDraw();
  }

  function handleBookPointTap(point) {
    if (!state.bookPointMode || !state.book || !state.bookImg) return;
    const scale = bookScaleForPick();
    if (!scale) return;
    state.bookPointError = '';
    const a = state.bookPointA;
    if (!a) {
      state.bookPointA = point;
      updateBookPickUI(true);
      scheduleDraw();
      return;
    }
    const naturalWidth = state.bookImg.naturalWidth || 0;
    const thickness = round2((Math.abs(point.x - a.x) * naturalWidth) / scale);
    if (thickness < 0.01) {
      state.bookPointError = 'Точки получились слишком близко: толщина меньше 0,01 см. Коснитесь второй точки дальше от первой.';
      updateBookPickUI(true);
      scheduleDraw();
      return;
    }
    if (thickness > 100) {
      state.bookPointError = 'Точки получились слишком далеко: толщина больше 100 см. Отметьте первую точку заново.';
      state.bookPointA = null;
      updateBookPickUI(true);
      scheduleDraw();
      return;
    }
    const index = selectedBookIndex();
    if (index == null) return;
    const added = state.bookAddMode;
    setBookOverride(index, {
      thickness,
      points: { a: { x: a.x, y: a.y }, b: { x: point.x, y: point.y } },
    });
    state.bookPointMode = false;
    state.bookPointA = null;
    state.bookPointError = '';
    state.bookAddMode = false;
    state.bookEditOpen = false;
    resetBookEditHint();
    renderAll();
    if (added) dom.btnAddBook.focus();
    else dom.btnEditThickness.focus();
    toast(added
      ? `Книга ${index} добавлена: толщина по двум точкам ${fmtCm(thickness)} см.`
      : `${bookIsMultiple() ? `Книга ${index}: ` : ''}толщина по двум точкам: ${fmtCm(thickness)} см.`);
  }

  /** Удалить книгу (найденную моделью или добавленную вручную) из списка и всех расчётов. */
  function deleteBook(index) {
    if (!state.book || state.bookBusy || state.bookRotating || index == null) return;
    const target = bookByIndex(index);
    if (!target) return;
    if (state.bookPointMode || state.bookAddMode || state.bookEditOpen) {
      cancelBookPicking();
      state.bookEditOpen = false;
      resetBookEditHint();
    }
    // Если это была незавершённая ручная книга, cancelBookPicking уже удалил её.
    if (!bookByIndex(index)) {
      renderAll();
      dom.btnAddBook.focus();
      toast(`Книга ${index} удалена.`);
      return;
    }
    const before = bookList();
    const position = Math.max(0, before.findIndex((item) => item.index === index));
    const wasSelected = state.bookSelected === index;
    if (target.extra) {
      state.bookExtras = state.bookExtras.filter((item) => item.index !== index);
    } else if (!state.bookDeleted.includes(index)) {
      state.bookDeleted.push(index);
    }
    delete state.bookOverrides[String(index)];
    if (wasSelected) {
      const after = bookList();
      const next = after.length
        ? after[Math.min(position, after.length - 1)]
        : null;
      state.bookSelected = next ? next.index : null;
    }
    renderAll();
    const remaining = bookList();
    const focusTarget = wasSelected && remaining.length
      ? (bookIsMultiple()
          ? dom.bookList.querySelector(`.book-item[data-book-index="${state.bookSelected}"]`)
          : dom.btnEditThickness)
      : (wasSelected ? dom.btnAddBook : dom.bookList.querySelector('.book-item'));
    if (focusTarget && typeof focusTarget.focus === 'function') focusTarget.focus();
    toast(`Книга ${index} удалена из списка и расчёта.`);
  }

  /** Выбрать книгу в списке «Книги на фото» (толщина, ручные правки и вердикт — для неё). */
  function selectBook(index) {
    if (!state.book || state.bookBusy || index === state.bookSelected) return;
    if (!bookByIndex(index)) return;
    if (state.bookPointMode || state.bookEditOpen || state.bookAddMode) {
      cancelBookPicking();
      state.bookEditOpen = false;
      resetBookEditHint();
    }
    state.bookSelected = index;
    renderBook();
    renderResults();
    renderControls();
    scheduleDraw();
  }

  /** Перевести нормированную точку на фото при повороте на delta (по часовой стрелке). */
  function rotateNormalizedPoint(point, delta) {
    const x = clamp01(point.x);
    const y = clamp01(point.y);
    if (delta === 90) return { x: clamp01(1 - y), y: x };
    if (delta === 180) return { x: clamp01(1 - x), y: clamp01(1 - y) };
    if (delta === 270) return { x: y, y: clamp01(1 - x) };
    return { x, y };
  }

  // ------------------------------------------------------------------ //
  // Поворот фото новой книги на 90° (клиентский, без изменений API)
  // ------------------------------------------------------------------ //

  function drawRotatedToCanvas(img, rotation) {
    const w = img.naturalWidth || 1;
    const h = img.naturalHeight || 1;
    const swap = rotation === 90 || rotation === 270;
    const canvas = document.createElement('canvas');
    canvas.width = swap ? h : w;
    canvas.height = swap ? w : h;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    // Подложка на случай PNG с прозрачностью: после поворота сохраняем в JPEG.
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.translate(canvas.width / 2, canvas.height / 2);
    ctx.rotate((rotation * Math.PI) / 180);
    ctx.drawImage(img, -w / 2, -h / 2, w, h);
    return canvas;
  }

  function canvasToBlob(canvas, type, quality) {
    return new Promise((resolve, reject) => {
      if (!canvas.toBlob) {
        reject(new Error('toBlob не поддерживается'));
        return;
      }
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error('Не удалось подготовить изображение'));
      }, type, quality);
    });
  }

  function decodeImageUrl(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Не удалось декодировать изображение'));
      img.src = url;
    });
  }

  async function rotateBook(delta) {
    if (!state.bookOriginalImg || !state.bookOriginalFile || state.bookBusy || state.bookRotating) return;
    const rotation = (state.bookRotation + delta + 360) % 360;
    const seq = ++state.bookRotateSeq;
    state.bookRotating = true;
    renderBook();

    let nextImg = null;
    let nextUrl = null;
    let nextFile = null;
    try {
      if (rotation === 0) {
        // Возврат к исходному файлу без повторного сжатия.
        nextImg = state.bookOriginalImg;
        nextUrl = state.bookOriginalUrl;
        nextFile = state.bookOriginalFile;
      } else {
        const canvas = drawRotatedToCanvas(state.bookOriginalImg, rotation);
        let blob = await canvasToBlob(canvas, 'image/jpeg', 0.92);
        const limit = MAX_UPLOAD_MB * 1024 * 1024;
        if (blob.size > limit) blob = await canvasToBlob(canvas, 'image/jpeg', 0.82);
        if (blob.size > limit) throw new Error('Повёрнутое фото получилось больше 20 МБ');
        const rotatedUrl = URL.createObjectURL(blob);
        let decoded = null;
        try {
          decoded = await decodeImageUrl(rotatedUrl);
        } catch (err) {
          URL.revokeObjectURL(rotatedUrl);
          throw err;
        }
        const base = (state.bookOriginalFile.name || 'book').replace(/\.[^.]+$/, '');
        nextImg = decoded;
        nextUrl = rotatedUrl;
        nextFile = new File([blob], `${base}-rot${rotation}.jpg`, { type: 'image/jpeg' });
      }
    } catch (err) {
      if (seq === state.bookRotateSeq) {
        state.bookRotating = false;
        renderBook();
        toast('Не удалось повернуть фото. Попробуйте ещё раз.');
      }
      return;
    }

    // Пока готовился файл, пользователь мог выбрать другое фото.
    if (seq !== state.bookRotateSeq) {
      if (rotation !== 0 && nextUrl) URL.revokeObjectURL(nextUrl);
      return;
    }

    const previousRotatedUrl = state.bookRotatedUrl;
    const previousRotation = state.bookRotation;
    const pointDelta = ((rotation - previousRotation) % 360 + 360) % 360;
    state.bookRotating = false;
    state.bookRotation = rotation;
    state.bookImg = nextImg;
    state.bookFile = nextFile;
    state.bookRotatedUrl = rotation === 0 ? null : nextUrl;
    // Точки ручного замера толщины всех книг переносятся вместе с повёрнутым фото.
    for (const key of Object.keys(state.bookOverrides)) {
      const override = state.bookOverrides[key];
      if (!override || !override.points || !override.points.a || !override.points.b) continue;
      state.bookOverrides[key] = Object.assign({}, override, {
        points: {
          a: rotateNormalizedPoint(override.points.a, pointDelta),
          b: rotateNormalizedPoint(override.points.b, pointDelta),
        },
      });
    }
    // Старый результат относится к прежней ориентации — сбрасываем его.
    state.book = null;
    state.bookError = null;
    state.bookEditOpen = false;
    resetBookEditHint();
    setBookStageRatio(nextImg);
    if (previousRotatedUrl && previousRotatedUrl !== state.bookRotatedUrl) {
      URL.revokeObjectURL(previousRotatedUrl);
    }
    requestBook();
  }

  function renderAll() {
    renderControls();
    renderResults();
    renderBook();
    scheduleDraw();
  }

  // ------------------------------------------------------------------ //
  // События
  // ------------------------------------------------------------------ //

  function selectShelf(index) {
    if (!state.result) return;
    const shelves = state.result.shelves;
    const next = Math.min(Math.max(0, index), shelves.length - 1);
    if (next === state.selectedShelf) return;
    state.selectedShelf = next;
    resetShelfWidthError();
    renderResults();
    renderBook();
    renderControls();
    scheduleDraw();
  }

  function bindEvents() {
    // Левая колонка
    bindDropzone(dom.shelfDrop, dom.shelfInput, loadShelfFile);
    bindDropzone(dom.bookDrop, dom.bookInput, loadBookFile);

    dom.btnCalc.addEventListener('click', () => requestShelf());
    dom.btnResetLine.addEventListener('click', resetLine);
    dom.btnAddShelf.addEventListener('click', addEmptyShelf);
    dom.btnRetryShelf.addEventListener('click', () => requestShelf());
    dom.btnRetryBook.addEventListener('click', () => requestBook());

    // Новая книга: поворот фото и ручная правка толщины
    dom.bookRotateLeft.addEventListener('click', () => rotateBook(-90));
    dom.bookRotateRight.addEventListener('click', () => rotateBook(90));
    dom.btnEditThickness.addEventListener('click', openBookEdit);
    dom.btnCancelThickness.addEventListener('click', () => closeBookEdit({ refocus: true }));
    dom.btnAutoThickness.addEventListener('click', clearManualThickness);
    dom.btnDeleteBook.addEventListener('click', () => deleteBook(selectedBookIndex()));
    dom.btnPickThickness.addEventListener('click', onPickThicknessClick);
    dom.btnAddBook.addEventListener('click', onAddBookClick);
    dom.bookList.addEventListener('click', (event) => {
      const remove = event.target.closest ? event.target.closest('[data-delete-book]') : null;
      if (remove) {
        event.preventDefault();
        deleteBook(Number(remove.dataset.deleteBook));
        return;
      }
      const item = event.target.closest ? event.target.closest('.book-item') : null;
      if (item) selectBook(Number(item.dataset.bookIndex));
    });

    // Ручная длина полки
    dom.btnApplyShelfWidth.addEventListener('click', applyManualShelfWidth);
    dom.btnAutoShelfWidth.addEventListener('click', clearManualShelfWidth);
    dom.manualShelfWidth.addEventListener('input', () => {
      state.widthError = '';
      dom.manualShelfWidth.removeAttribute('aria-invalid');
      dom.shelfWidthHint.classList.remove('is-error');
      const fresh = freshShelf();
      dom.shelfWidthHint.textContent = shelfWidthHintText(fresh ? fresh.shelf : null);
    });
    dom.manualShelfWidth.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter') return;
      event.preventDefault();
      applyManualShelfWidth();
    });
    dom.bookEditForm.addEventListener('submit', applyManualThickness);
    dom.bookThicknessInput.addEventListener('input', () => {
      resetBookEditHint();
    });
    dom.bookEditForm.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      closeBookEdit({ refocus: true });
    });
    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape' || !state.bookPointMode) return;
      event.preventDefault();
      const wasAdd = state.bookAddMode;
      cancelBookPicking();
      renderAll();
      if (wasAdd) dom.btnAddBook.focus();
    });

    dom.refCm.addEventListener('input', () => onReferenceLengthChanged(false));
    dom.refCm.addEventListener('change', () => onReferenceLengthChanged(true));
    dom.showBoxes.addEventListener('change', () => {
      state.showBoxes = dom.showBoxes.checked;
      scheduleDraw();
    });

    // Вкладки полок (делегирование, чтобы не перепривязывать обработчики)
    dom.shelfTabs.addEventListener('click', (event) => {
      const tab = event.target.closest ? event.target.closest('.tab') : null;
      if (tab) selectShelf(Number(tab.dataset.index));
    });
    dom.shelfTabs.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
      const tabs = Array.from(dom.shelfTabs.querySelectorAll('.tab'));
      const current = tabs.indexOf(document.activeElement);
      if (current < 0) return;
      event.preventDefault();
      const dir = event.key === 'ArrowRight' ? 1 : -1;
      const next = tabs[(current + dir + tabs.length) % tabs.length];
      selectShelf(Number(next.dataset.index));
      const refocused = dom.shelfTabs.querySelector('.tab[aria-selected="true"]');
      if (refocused) refocused.focus();
    });

    // Файл, уроненный мимо зоны загрузки, не должен открываться в браузере.
    window.addEventListener('dragover', (event) => event.preventDefault());
    window.addEventListener('drop', (event) => event.preventDefault());
  }

  // ------------------------------------------------------------------ //
  // Старт
  // ------------------------------------------------------------------ //

  function init() {
    initTheme();
    initCards();
    bindCanvas();
    bindEvents();

    // Начальные значения полей калибровки
    dom.refCm.value = String(state.refCm);
    dom.showBoxes.checked = state.showBoxes;
    updateCalibrationLabels();
    renderAll();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
