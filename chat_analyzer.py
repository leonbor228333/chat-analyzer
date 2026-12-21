# Chat Analyzer: анализ выгрузки сообщений из CSV в Google Colab.
# Вставьте весь файл в одну ячейку и нажмите Shift+Enter.

import base64
import html
import io
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display

# ---------------- Настройки ----------------
FILE_PATH = ""        # пусто: взять CSV из папки или открыть окно загрузки
TEXT_COL = None       # заполните, если колонка определилась неверно
DATE_COL = None
AUTHOR_COL = None

FILE_PATH = os.environ.get("CHAT_FILE", FILE_PATH)
WORK_DIR = Path("/content") if Path("/content").is_dir() else Path.cwd()

try:
    from google.colab import files as colab_files
except ImportError:
    colab_files = None

INK, CLAY, OCHRE, SAGE, SAND = "#17324D", "#C8553D", "#E0A458", "#588B8B", "#F4EFE6"
LINE_COLORS = [CLAY, INK, SAGE, OCHRE, "#7D5BA6", "#6B705C"]
DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#B8B2A7",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK, "font.size": 10,
})
REPORT = []           # части будущего HTML-отчета


# ---------------- Вывод ----------------
def num(value):
    return f"{int(value):,}".replace(",", " ")


def esc(value):
    return html.escape(str(value))


def emit(markup, report=True):
    """Показать HTML в ячейке и запомнить его для отчета."""
    display(HTML(f"<div style='font-family:Georgia,serif;color:{INK}'>{markup}</div>"))
    if report:
        REPORT.append(markup)


def heading(text):
    emit(f"<h2 style='margin:28px 0 10px;padding-left:12px;border-left:6px solid {CLAY};"
         f"color:{INK};background:white'>{esc(text)}</h2>")


def note(text):
    emit(f"<p style='color:#6B6459;background:white;font-size:14px'>{esc(text)}</p>")


def table(rows, columns):
    head = "".join(f"<th style='text-align:left;padding:7px 14px;background:{INK};color:white'>{esc(c)}</th>"
                   for c in columns)
    body = "".join(
        f"<tr style='background:{SAND if i % 2 else 'white'};color:{INK}'>"
        + "".join(f"<td style='text-align:left;padding:7px 14px'>{esc(v)}</td>" for v in row) + "</tr>"
        for i, row in enumerate(rows))
    emit(f"<table style='border-collapse:collapse;font-size:14px'><tr>{head}</tr>{body}</table>")


def tiles(items, report=True):
    emit("<div style='display:flex;flex-wrap:wrap;gap:10px'>" + "".join(
        f"<div style='background:{SAND};color:{INK};padding:14px 18px;min-width:125px;"
        f"border-top:4px solid {OCHRE}'><div style='font-size:25px;font-weight:bold'>{esc(v)}</div>"
        f"<div style='font-size:13px'>{esc(label)}</div></div>" for label, v in items) + "</div>", report)


def finish_plot(fig, report=True):
    fig.tight_layout()
    if report:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        code = base64.b64encode(buf.getvalue()).decode()
        REPORT.append(f"<img src='data:image/png;base64,{code}' style='max-width:100%'>")
    plt.show()
    plt.close(fig)


def bar_list(ax, pairs, title, color):
    """Горизонтальный рейтинг: самое большое значение сверху."""
    ax.set_title(title)
    if not pairs:
        ax.text(.5, .5, "нет данных", ha="center", va="center", color="#8A8378")
        ax.axis("off")
        return
    names = [str(k).replace("$", r"\$")[:38] for k, _ in pairs]
    values = [v for _, v in pairs]
    bars = ax.barh(range(len(pairs)), values, color=color)
    ax.set_yticks(range(len(pairs)), names)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[num(v) for v in values], padding=3, fontsize=9)
    ax.margins(x=.12)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)


# ---------------- Загрузка файла ----------------
def locate_file():
    if FILE_PATH:
        if not Path(FILE_PATH).is_file():
            raise FileNotFoundError(f"Файл не найден: {FILE_PATH}")
        return Path(FILE_PATH)
    found = sorted(WORK_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if found:
        return found[-1]
    if colab_files:
        print("Выберите CSV-файл с сообщениями")
        uploaded = colab_files.upload()
        if uploaded:
            return Path(next(iter(uploaded))).resolve()
    raise FileNotFoundError(f"Положите CSV в {WORK_DIR} или укажите FILE_PATH")


def load_csv(path):
    data = Path(path).read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    try:
        content = data.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1251"
        content = data.decode(encoding, errors="replace")

    # Пробуем каждый разделитель на начале файла. Верный дает больше колонок без сбоев.
    best_sep, best_score = ",", 0
    for sep in [",", ";", "\t", "|"]:
        try:
            part = pd.read_csv(io.StringIO(content), sep=sep, nrows=300, on_bad_lines="skip")
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        score = part.shape[1] * len(part) if part.shape[1] > 1 else 0
        if score > best_score:
            best_sep, best_score = sep, score
    frame = pd.read_csv(io.StringIO(content), sep=best_sep, on_bad_lines="skip", low_memory=False)
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame, encoding, best_sep


# ---------------- Поиск нужных колонок ----------------
NAMES = {
    "text": ["text", "message", "content", "body", "caption", "текст", "сообщ", "содерж"],
    "date": ["date", "time", "created", "sent", "дата", "время"],
    "author": ["author", "sender", "from", "user", "name", "автор", "отправ", "пользов", "имя"],
    "metric": ["view", "like", "reaction", "forward", "share", "comment", "repl",
               "просмотр", "лайк", "реакц", "репост", "коммент"],
}


def name_matches(column, role):
    return any(key in column.lower() for key in NAMES[role])


def to_dates(series):
    """Даты в местном времени выгрузки: часовой пояс отбрасывается, часы не сдвигаются."""
    if pd.api.types.is_numeric_dtype(series):
        middle = series.median()
        for unit, low, high in (("s", 5e8, 4e9), ("ms", 5e11, 4e12)):
            if low < middle < high:
                return pd.to_datetime(series, unit=unit, errors="coerce")
        return pd.Series(pd.NaT, index=series.index)
    raw = series.astype("string").str.strip()
    raw = raw.str.replace(r"(?<=\d)\s*(?:Z|UTC|(?:UTC)?[+-]\d{2}:?\d{2})$", "", regex=True)
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    iso = raw.str.match(r"\d{4}-\d{1,2}-\d{1,2}", na=False)
    result[iso] = pd.to_datetime(raw[iso], errors="coerce", format="mixed")
    rest = raw[~iso & raw.str.contains(r"\d", na=False)]
    if len(rest):
        # 03/25/2024 возможно только в американской записи, иначе первым идет день
        second = pd.to_numeric(rest.str.extract(r"^\d{1,2}/(\d{1,2})/")[0], errors="coerce")
        result[rest.index] = pd.to_datetime(rest, errors="coerce", format="mixed",
                                            dayfirst=not (second > 12).any())
    return result


def is_textual(series):
    return not (pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series))


def find_columns(frame):
    for chosen in (TEXT_COL, DATE_COL, AUTHOR_COL):
        if chosen and chosen not in frame.columns:
            raise KeyError(f"Колонки «{chosen}» нет. Есть: {', '.join(frame.columns)}")
    avg_len = {c: frame[c].dropna().astype(str).str.len().mean() if frame[c].notna().any() else 0
               for c in frame.columns}

    date_col, dates = DATE_COL, None
    if date_col:
        dates = to_dates(frame[date_col])
    else:
        order = sorted((c for c in frame.columns if c != TEXT_COL), key=lambda c: not name_matches(c, "date"))
        for c in order:
            if avg_len[c] > 40 or (not name_matches(c, "date") and not is_textual(frame[c])):
                continue
            parsed = to_dates(frame[c])
            if parsed.dt.year.between(1995, 2100).mean() > .6:
                date_col, dates = c, parsed
                break

    textual = [c for c in frame.columns if is_textual(frame[c]) and c != date_col]
    text_col = TEXT_COL
    if not text_col:
        pool = [c for c in textual if name_matches(c, "text") and c != AUTHOR_COL] \
            or [c for c in textual if c != AUTHOR_COL]
        if not pool:
            raise ValueError("Не найдена колонка с текстом. Укажите TEXT_COL вручную.")
        text_col = max(pool, key=avg_len.get)

    author_col = AUTHOR_COL
    if not author_col:
        pool = [c for c in textual if c != text_col and name_matches(c, "author")
                and "id" not in re.split(r"[\W_]+", c.lower()) and 0 < avg_len[c] < 60]
        author_col = max(pool, key=lambda c: frame[c].notna().mean(), default=None)

    metrics = [c for c in frame.columns if c not in (text_col, date_col, author_col)
               and name_matches(c, "metric") and "id" not in re.split(r"[\W_]+", c.lower())
               and pd.api.types.is_numeric_dtype(frame[c]) and frame[c].notna().sum() >= 3]
    return text_col, date_col, dates, author_col, metrics


# ---------------- Работа со словами ----------------
STOPWORDS = set("""
а без более больше будем будет будете будто буду будут бы был была были было быть в вам вами вас ваш ваша ваше ваши
ведь весь во вот впрочем все всегда всего всем всеми всех всю вы где да даже два для до другой его ее ей ему если есть
еще ж же за зачем здесь и из или им ими иногда их к как какая какие какой когда конечно который которая которое которые
которого которой котором которых кто куда ли либо лишь между меня мне много может можно мой моя мы на над надо наш наша
наше наши нашего нашей нас не него нее ней нет ни нибудь никогда ним них ничего но ну о об один он она они оно опять от
очень перед по под после потом потому почему почти при про просто раз разве с сам сама сами свой своя свое свои своего
своей своих себе себя сейчас со совсем так такая такие такое такой там тебе тебя тем теперь то тобой тогда того тоже
только том тот три тут ты у уж уже хоть хотя чего чей чем через что чтоб чтобы чуть эта эти этим этих это этого этой
этом этот эту я также нужно
a about all an and are as at be been but by can do for from had has have he her his how i if in is it its just me my no
not of on or our she so some than that the their them then there they this to too up us was we were what when which who
will with would you your
""".split())
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.I)
DOMAIN = re.compile(r"(?:https?://)?(?:www\.)?([^/\s:?#]+)", re.I)
TAG = re.compile(r"(?<!\w)#\w+")
MENTION = re.compile(r"(?<![\w.])@\w{3,}")
WORD = re.compile(r"[a-zа-я]+(?:-[a-zа-я]+)*")
EMOJI = re.compile("[\U0001F300-\U0001F3FA\U0001F400-\U0001FAFF\u2600-\u27BF]")

# Корни слов. Короткие слова сравниваются целиком, чтобы «ура» не совпало с «Уралом».
GOOD = tuple("""спасиб благодар поздрав отличн прекрасн замечательн радост радуе счастлив счасть успешн побед
молодец молодц классн вдохнов интересн удачн полезн удобн вкусн рекоменд понравил горжусь гордим любим
excellent awesome thank""".split())
BAD = tuple("""плох проблем ошибк грустн ужас кошмар отмен опасн конфликт авари скорб погиб печаль обидн обидел
провал неудач тревог тревож страшн жалоб недовол сожален разочар сломал слома опозда задерж бесит невозможн
terribl awful problem""".split())
GOOD_WORDS = set("ура рад рада рады супер класс круто здорово успех успехи люблю удачи great good love".split())
BAD_WORDS = set("жаль увы беда bad sad".split())


def clean_words(text):
    return WORD.findall(MENTION.sub(" ", URL.sub(" ", text.lower().replace("ё", "е"))))


def keywords(words):
    return [w for w in words if len(w) > 2 and w not in STOPWORDS]


def mood_score(words):
    """Плюс за позитивное слово, минус за негативное. «Не» перед словом меняет знак."""
    score = 0
    for i, w in enumerate(words):
        good, bad = w in GOOD_WORDS or w.startswith(GOOD), w in BAD_WORDS or w.startswith(BAD)
        value = int(good) - int(bad)
        if value and any(prev in ("не", "без", "нет", "not") for prev in words[max(0, i - 2):i]):
            value = -value
        score += value
    return score


# ---------------- Подготовка таблицы ----------------
SOURCE = locate_file()
RAW, ENCODING, SEPARATOR = load_csv(SOURCE)
TEXT, DATE, PARSED_DATES, AUTHOR, METRICS = find_columns(RAW)

DF = pd.DataFrame({"text": RAW[TEXT].fillna("").astype(str).str.strip()})
DF["date"] = PARSED_DATES if PARSED_DATES is not None else pd.NaT
DF["author"] = RAW[AUTHOR].fillna("Без имени").astype(str).str.strip() if AUTHOR else "Без имени"
for metric in METRICS:
    DF[f"metric: {metric}"] = RAW[metric]
METRIC_COLS = [f"metric: {m}" for m in METRICS]
EMPTY = int(DF["text"].eq("").sum())
DF = DF[DF["text"].ne("")].sort_values("date", kind="stable").reset_index(drop=True)
if DF.empty:
    raise ValueError(f"В колонке «{TEXT}» нет ни одного сообщения с текстом")

DF["length"] = DF["text"].str.len()
_words = DF["text"].map(clean_words)
DF["words"] = _words.map(len)
DF["keywords"] = _words.map(keywords)
DF["mood"] = _words.map(mood_score)
DF["mood_name"] = np.select([DF["mood"] > 0, DF["mood"] < 0], ["позитивное", "негативное"], "нейтральное")
VOCAB = Counter(w for row in DF["keywords"] for w in row)

DATED = DF.dropna(subset=["date"])
HAS_DATES = len(DATED) > 0
HAS_HOURS = HAS_DATES and bool((DATED["date"] != DATED["date"].dt.normalize()).any())
HAS_AUTHORS = AUTHOR is not None and DF["author"].nunique() > 1
SPAN = (DATED["date"].max().normalize() - DATED["date"].min().normalize()).days + 1 if HAS_DATES else 0
STEP = "D" if SPAN <= 45 else "W" if SPAN <= 240 else "MS"
STEP_NAME = {"D": "по дням", "W": "по неделям", "MS": "по месяцам"}


def counts_by(frame, step):
    """Число сообщений за каждый период, включая пустые периоды."""
    line = DATED.set_index("date").resample(step).size() * 0
    own = frame.dropna(subset=["date"])
    if len(own):
        line = line.add(own.set_index("date").resample(step).size(), fill_value=0)
    return line.astype(int)


# ---------------- 1. Обзор ----------------
def show_overview():
    emit(f"<div style='background:{INK};color:white;padding:26px 30px'><div style='font-size:32px;"
         f"font-weight:bold'>Chat Analyzer</div><div style='color:{OCHRE};margin-top:6px'>"
         f"{esc(SOURCE.name)}</div></div>")
    items = [("сообщений", num(len(DF))), ("слов", num(DF["words"].sum())),
             ("разных ключевых слов", num(len(VOCAB))), ("символов, медиана", num(DF["length"].median()))]
    if HAS_AUTHORS:
        items.insert(1, ("авторов", num(DF["author"].nunique())))
    if HAS_DATES:
        items.append(("дней в периоде", num(SPAN)))
    tiles(items)
    if HAS_DATES:
        note(f"Период: {DATED['date'].min():%d.%m.%Y} - {DATED['date'].max():%d.%m.%Y}")

    heading("Структура файла")
    sep_name = {",": "запятая", ";": "точка с запятой", "\t": "табуляция", "|": "вертикальная черта"}[SEPARATOR]
    table([("Текст", TEXT), ("Дата", DATE or "не найдена"), ("Автор", AUTHOR or "не найден"),
           ("Метрики", ", ".join(METRICS) or "нет"), ("Кодировка", ENCODING), ("Разделитель", sep_name),
           ("Строк в файле", num(len(RAW))), ("Без текста", num(EMPTY)),
           ("Повторов текста", num(DF["text"].duplicated().sum())),
           ("Без распознанной даты", num(len(DF) - len(DATED)))], ["Что", "Значение"])
    emit("<br>")
    table([(c, f"{RAW[c].notna().mean():.0%}", num(RAW[c].nunique())) for c in RAW.columns],
          ["Колонка", "Заполнено", "Разных значений"])


# ---------------- 2. Активность ----------------
def show_activity():
    if not HAS_DATES:
        return
    heading("Активность")
    daily = counts_by(DF, "D")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.bar(daily.index, daily.values, width=1, color=OCHRE, alpha=.6, label="за день")
    ax.plot(daily.index, daily.rolling(7, min_periods=1).mean(), color=INK, lw=2, label="среднее за 7 дней")
    ax.set_title("Сообщения по дням")
    ax.legend(frameon=False)
    finish_plot(fig)

    monthly = counts_by(DF, "MS")
    if len(monthly) > 1:
        fig, ax = plt.subplots(figsize=(12, 3.2))
        ax.bar(range(len(monthly)), monthly.values,
               color=[CLAY if v == monthly.max() else SAGE for v in monthly])
        every = max(1, len(monthly) // 18)
        ax.set_xticks(range(0, len(monthly), every), monthly.index.strftime("%m.%Y")[::every], rotation=45)
        ax.set_title("Сообщения по месяцам, рекорд выделен")
        finish_plot(fig)

    if HAS_HOURS:
        grid = pd.crosstab(DATED["date"].dt.weekday, DATED["date"].dt.hour)
        grid = grid.reindex(index=range(7), columns=range(24), fill_value=0)
        fig = plt.figure(figsize=(13, 4.4))
        ax = fig.add_subplot(1, 5, (1, 3))
        picture = ax.imshow(grid, cmap="YlOrBr", aspect="auto")
        ax.set_yticks(range(7), DAYS)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("час")
        ax.set_title("День недели и час")
        fig.colorbar(picture, ax=ax, label="сообщений")
        clock = fig.add_subplot(1, 5, (4, 5), projection="polar")
        clock.bar(np.arange(24) * np.pi / 12, grid.sum(), width=np.pi / 13, color=SAGE)
        clock.set_theta_zero_location("N")
        clock.set_theta_direction(-1)
        clock.set_xticks(np.arange(0, 24, 3) * np.pi / 12, range(0, 24, 3))
        clock.set_yticks([])
        clock.set_title("Часы активности", loc="center")
        finish_plot(fig)


# ---------------- 3. Рекорды ----------------
def show_records():
    heading("Рекорды")
    rows = []
    if HAS_DATES:
        daily = counts_by(DF, "D")
        rows.append(("Самый активный день", f"{daily.idxmax():%d.%m.%Y}, сообщений: {num(daily.max())}"))
        rows.append(("Главный день недели", DAYS[DATED["date"].dt.weekday.mode()[0]]))
        if HAS_HOURS:
            rows.append(("Главный час", f"{DATED['date'].dt.hour.mode()[0]:02d}:00"))
        active = daily > 0
        runs = active.groupby((active != active.shift()).cumsum()).agg(["first", "size"])
        rows.append(("Самая длинная серия дней подряд", f"{runs.loc[runs['first'], 'size'].max()} дн."))
        silent = runs.loc[~runs["first"], "size"]
        if len(silent):
            rows.append(("Самая долгая тишина", f"{silent.max()} дн. без сообщений"))
    if HAS_AUTHORS:
        top = DF["author"].value_counts()
        rows.append(("Самый активный автор", f"{top.index[0]}, сообщений: {num(top.iloc[0])}"))
    rows.append(("Самое длинное сообщение", f"{num(DF['length'].max())} симв."))
    if VOCAB:
        word, count = VOCAB.most_common(1)[0]
        rows.append(("Самое частое слово", f"{word}, раз: {num(count)}"))
    table(rows, ["Рекорд", "Значение"])


# ---------------- 4. Авторы ----------------
def show_authors():
    if not HAS_AUTHORS:
        return
    heading("Авторы")
    top = DF["author"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(11, 1 + .36 * len(top)))
    bar_list(ax, list(top.items()), "Кто пишет больше всех", INK)
    finish_plot(fig)
    rows = []
    for name in top.index:
        own = DF[DF["author"] == name]
        days = own["date"].dropna()
        rows.append((name, num(len(own)), f"{len(own) / len(DF):.1%}", num(own["length"].mean()),
                     f"{days.min():%d.%m.%Y}" if len(days) else "", f"{days.max():%d.%m.%Y}" if len(days) else ""))
    table(rows, ["Автор", "Сообщений", "Доля", "Средняя длина", "Первое", "Последнее"])


# ---------------- 5. Длина ----------------
def show_lengths():
    heading("Длина сообщений")
    labels = ["до 20", "21-50", "51-100", "101-300", "301-1000", "больше 1000"]
    groups = pd.cut(DF["length"], [0, 20, 50, 100, 300, 1000, np.inf], labels=labels)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 3.6))
    edges = np.unique(np.geomspace(1, max(10, DF["length"].max()) + 1, 35))
    left.hist(DF["length"], bins=edges, color=SAGE)
    left.set_xscale("log")
    left.set_title("Распределение, символы (лог. шкала)")
    bars = right.bar(labels, groups.value_counts().reindex(labels), color=OCHRE)
    right.bar_label(bars)
    right.set_title("Группы по длине")
    finish_plot(fig)


# ---------------- 6. Слова ----------------
def show_words():
    if not VOCAB:
        return
    heading("Слова")
    pairs = Counter(f"{a} {b}" for row in DF["keywords"] for a, b in zip(row, row[1:]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 8))
    bar_list(left, VOCAB.most_common(30), "30 частых слов", CLAY)
    bar_list(right, pairs.most_common(20), "20 частых пар слов", SAGE)
    finish_plot(fig)
    try:
        from wordcloud import WordCloud
    except ImportError:
        note("Для облака слов установите библиотеку: !pip install wordcloud")
        return
    cloud = WordCloud(width=1300, height=520, background_color=SAND, max_words=140, random_state=7,
                      color_func=lambda word, **_: LINE_COLORS[sum(map(ord, word)) % 3])
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.imshow(cloud.generate_from_frequencies(VOCAB))
    ax.axis("off")
    finish_plot(fig)


# ---------------- 7. Хэштеги, ссылки, эмодзи ----------------
def show_links():
    links = DF["text"].map(URL.findall)
    plain = DF["text"].str.replace(URL, " ", regex=True)
    tags = Counter(t.lower() for s in plain for t in TAG.findall(s))
    mentions = Counter(t.lower() for s in plain for t in MENTION.findall(s))
    sites = Counter(DOMAIN.match(u).group(1).lower().rstrip(".,)") for row in links for u in row)
    emoji = Counter(e for s in DF["text"] for e in EMOJI.findall(s))
    if not (tags or mentions or sites or emoji):
        return
    heading("Хэштеги, упоминания, ссылки и эмодзи")
    if tags or mentions or sites:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, data, title, color in zip(axes, (tags, mentions, sites),
                                          ("Хэштеги", "Упоминания", "Сайты"), (CLAY, SAGE, OCHRE)):
            bar_list(ax, data.most_common(10), title, color)
        finish_plot(fig)
    if emoji:
        emit("<div style='font-size:24px;background:white'>" + " &nbsp; ".join(
            f"{e}<span style='font-size:13px'> {n}</span>" for e, n in emoji.most_common(15)) + "</div>")


# ---------------- 8. Темы ----------------
def show_topics():
    docs = DF.loc[DF["keywords"].map(len) >= 3, "keywords"].map(" ".join)
    if len(docs) < 40:
        return
    try:
        from sklearn.decomposition import NMF
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return
    heading("Темы")
    count = min(6, max(2, len(docs) // 80))
    try:
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", min_df=3, max_df=.6, max_features=4000)
        matrix = vectorizer.fit_transform(docs)
        if matrix.shape[1] < count * 3:
            raise ValueError
    except ValueError:
        note("Для выделения тем слишком мало повторяющихся слов.")
        return
    model = NMF(count, init="nndsvda", random_state=7, max_iter=600)
    weights = model.fit_transform(matrix)
    known = weights.sum(axis=1) > 0
    share = np.bincount(weights[known].argmax(axis=1), minlength=count) / len(docs)
    terms = vectorizer.get_feature_names_out()
    table([(place, f"{share[i]:.0%}", ", ".join(terms[model.components_[i].argsort()[::-1][:8]]))
           for place, i in enumerate(share.argsort()[::-1], 1)], ["Тема", "Доля", "Ключевые слова"])
    note("Темы выделены по частоте слов (TF-IDF и NMF). Это подсказка, а не точная классификация.")


# ---------------- 9. Настроение ----------------
def show_mood():
    heading("Настроение")
    names = ["позитивное", "нейтральное", "негативное"]
    counts = DF["mood_name"].value_counts().reindex(names, fill_value=0)
    fig, axes = plt.subplots(1, 2 if HAS_DATES else 1, figsize=(13 if HAS_DATES else 7, 3.4), squeeze=False)
    bars = axes[0, 0].bar(names, counts, color=[SAGE, "#CFC8BB", CLAY])
    axes[0, 0].bar_label(bars, labels=[f"{v / len(DF):.0%}" for v in counts])
    axes[0, 0].set_title("Доля сообщений")
    if HAS_DATES:
        line = DATED.set_index("date")["mood"].resample(STEP).mean().dropna()
        axes[0, 1].axhline(0, color="#B8B2A7", lw=1)
        axes[0, 1].plot(line.index, line, color=CLAY, marker="o", ms=4)
        axes[0, 1].tick_params(axis="x", rotation=30)
        axes[0, 1].set_title(f"Средний индекс {STEP_NAME[STEP]}")
    finish_plot(fig)
    note("Оценка по небольшому словарю корней с учетом «не». Сарказм и контекст она не понимает.")


# ---------------- 10. Метрики ----------------
def show_metrics():
    if not METRICS:
        return
    heading("Просмотры и реакции")
    rows = [(m, num(DF[c].sum()), f"{DF[c].mean():.1f}", num(DF[c].max()))
            for m, c in zip(METRICS, METRIC_COLS) if DF[c].notna().any()]
    table(rows, ["Метрика", "Всего", "Среднее", "Максимум"])
    main = METRIC_COLS[0]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.scatter(DF["length"], DF[main], s=16, alpha=.4, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("длина, символы")
    ax.set_title(f"Длина сообщения и «{METRICS[0]}»")
    finish_plot(fig)
    emit(f"<p style='background:white'><b>Лучшие сообщения: {esc(METRICS[0])}</b></p>" + "".join(
        message_html(r, extra=num(r[main])) for _, r in DF.nlargest(3, main).iterrows()))


# ---------------- Команды ----------------
def message_html(row, query=None, extra=None):
    info = []
    if pd.notna(row["date"]):
        info.append(row["date"].strftime("%d.%m.%Y %H:%M" if HAS_HOURS else "%d.%m.%Y"))
    if HAS_AUTHORS:
        info.append(row["author"])
    if extra:
        info.append(extra)
    text = row["text"][:1000] + ("..." if len(row["text"]) > 1000 else "")
    if query:
        # Делим исходный текст, а экранируем уже части: иначе поиск «amp» сломал бы разметку
        parts = re.split(f"({re.escape(query)})", text, flags=re.I)
        body = "".join(f"<mark>{esc(p)}</mark>" if i % 2 else esc(p) for i, p in enumerate(parts))
    else:
        body = esc(text)
    body = body.replace("\n", "<br>")
    return (f"<div style='background:{SAND};color:{INK};padding:10px 16px;margin:8px 0;"
            f"border-left:4px solid {SAGE}'><small>{esc(' | '.join(info))}</small><br>{body}</div>")


def select(query=None, author=None):
    mask = pd.Series(True, index=DF.index)
    if query:
        mask &= DF["text"].str.contains(query, case=False, regex=False)
    if author:
        mask &= DF["author"] == author
    return DF[mask]


def find(query, author=None, limit=20):
    """Найти сообщения со словом или фразой."""
    found = select(query, author)
    emit(f"<p style='background:white'><b>Найдено: {num(len(found))}</b></p>", report=False)
    if HAS_DATES and len(found) > 1:
        line = counts_by(found, STEP)
        fig, ax = plt.subplots(figsize=(11, 2.4))
        ax.bar(line.index, line.values, width={"D": .8, "W": 5, "MS": 22}[STEP], color=OCHRE)
        ax.set_title(f"Когда писали, {STEP_NAME[STEP]}")
        finish_plot(fig, report=False)
    emit("".join(message_html(r, query) for _, r in found.head(limit).iterrows()), report=False)
    if len(found) > limit:
        print(f"Показаны первые {limit}. Все сообщения сохранит команда to_excel().")


def trend(words, step=None):
    """Сравнить частоту слов. step: D, W или M."""
    if not HAS_DATES:
        print("В файле нет дат, тренд построить нельзя.")
        return
    step = {"M": "MS"}.get(step, step) or STEP
    if step not in STEP_NAME:
        raise ValueError("step должен быть D, W или M")
    items = [w.strip() for w in (words.split(",") if isinstance(words, str) else words) if w.strip()]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    for i, word in enumerate(items):
        found = select(word)
        line = counts_by(found, step)
        ax.plot(line.index, line.values, lw=2, marker="o", ms=3, color=LINE_COLORS[i % len(LINE_COLORS)],
                label=f"{word} ({len(found)})")
    if items:
        ax.legend(frameon=False)
    ax.set_title(f"Сообщения со словами, {STEP_NAME[step]}")
    finish_plot(fig, report=False)


def author(name):
    """Показать профиль автора."""
    own = select(author=name)
    if own.empty:
        print("Такого автора нет. Посмотрите DF['author'].unique()")
        return
    items = [("сообщений", num(len(own))), ("место", (DF["author"].value_counts() > len(own)).sum() + 1),
             ("средняя длина", num(own["length"].mean()))]
    days = own["date"].dropna()
    if HAS_HOURS and len(days):
        items.append(("любимый час", f"{days.dt.hour.mode()[0]:02d}:00"))
    emit(f"<h3 style='background:white;color:{INK}'>{esc(name)}</h3>", report=False)
    tiles(items, report=False)
    top = Counter(w for row in own["keywords"] for w in row).most_common(10)
    emit("<p style='background:white'>Частые слова: "
         + esc(", ".join(f"{w} ({n})" for w, n in top)) + "</p>", report=False)


def lucky():
    """Показать случайное сообщение."""
    pool = DF[DF["length"] >= 40]
    emit(message_html((pool if len(pool) else DF).sample(1).iloc[0]), report=False)


def deliver(path):
    print(f"Сохранено: {path}")
    if colab_files:
        colab_files.download(str(path))


def to_excel(query=None, author=None, path=None):
    """Сохранить все или найденные сообщения в Excel."""
    path = Path(path or WORK_DIR / "messages.xlsx")
    data = select(query, author)[["date", "author", "text", "length", "mood_name"] + METRIC_COLS].copy()
    for c in ("author", "text"):       # управляющие символы Excel не принимает
        data[c] = data[c].str.replace(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", regex=True).str[:32767]
    data.columns = ["Дата", "Автор", "Текст", "Длина", "Настроение"] + METRICS
    with pd.ExcelWriter(path, engine="openpyxl", datetime_format="DD.MM.YYYY HH:MM") as writer:
        data.to_excel(writer, index=False, sheet_name="Сообщения")
        sheet = writer.sheets["Сообщения"]
        for row in sheet.iter_rows():
            for cell in row:
                if cell.data_type == "f":     # текст, начинающийся с «=», не должен стать формулой
                    cell.data_type = "s"
        for letter, width in zip("ABCDE", (18, 24, 90, 10, 15)):
            sheet.column_dimensions[letter].width = width
        sheet.freeze_panes = "A2"
    deliver(path)


def report(path=None):
    """Сохранить весь анализ в один HTML-файл."""
    path = Path(path or WORK_DIR / "chat_report.html")
    path.write_text(
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width'><title>Отчет Chat Analyzer</title>"
        f"<style>body{{max-width:1080px;margin:0 auto;padding:24px;font-family:Georgia,serif;color:{INK}}}"
        "table{display:block;overflow-x:auto}</style></head><body>" + "\n".join(REPORT)
        + f"<p><small>Создано {datetime.now():%d.%m.%Y %H:%M}</small></p></body></html>", encoding="utf-8")
    deliver(path)


# ---------------- Панель ----------------
def show_panel():
    try:
        import ipywidgets as w
    except ImportError:
        return

    def page(controls, action, start=False):
        """Вкладка: элементы управления, кнопка и место для результата."""
        button, out = w.Button(description="Показать", button_style="warning"), w.Output()

        def run(_=None):
            with out:
                out.clear_output(wait=True)
                action()
        button.on_click(run)
        if start:
            run()
        return w.VBox([w.HBox(controls + [button]), out])

    names = list(DF["author"].value_counts().index[:300])
    query = w.Text(placeholder="слово или фраза")
    who = w.Dropdown(options=[("Все авторы", None)] + [(n, n) for n in names])
    words = w.Text(value=", ".join(k for k, _ in VOCAB.most_common(3)))
    step = w.Dropdown(options=[("дни", "D"), ("недели", "W"), ("месяцы", "MS")], value=STEP)
    person = w.Dropdown(options=names)

    pages = [("Поиск", page([query, who], lambda: query.value.strip() and find(query.value.strip(), who.value)))]
    if HAS_DATES:
        pages.append(("Тренд слов", page([words, step], lambda: trend(words.value, step.value))))
    if HAS_AUTHORS:
        pages.append(("Автор", page([person], lambda: author(person.value))))
    pages.append(("Случайное сообщение", page([], lucky, start=True)))
    tabs = w.Tab([p for _, p in pages])
    for i, (title, _) in enumerate(pages):
        tabs.set_title(i, title)
    display(tabs)


# ---------------- Запуск ----------------
for section in (show_overview, show_activity, show_records, show_authors, show_lengths, show_words,
                show_links, show_topics, show_mood, show_metrics):
    section()
show_panel()
print("Команды: find('слово'), trend('слово1, слово2'), author('Имя'), lucky(), to_excel(), report()")
