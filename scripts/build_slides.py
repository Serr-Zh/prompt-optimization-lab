"""Build the editable defense deck from the saved, audited FormatLab run.

The analysis notes and selected highlights refer specifically to the submitted
experiment. Revisit their interpretation before publishing an alternative run.
"""
import json
import re
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as inch, Pt

INK, SOFT, DIM = "11253E", "F2F5F8", "475A72"
TEAL, TINT, MINT = "00766F", "DCF2ED", "69DAC8"
ORANGE, WARM, WHITE = "BE5025", "FBE9DD", "FFFFFF"
BLUE, PURPLE, GRAY = "3265AE", "7154AB", "667B92"
COLORS = dict(baseline=GRAY, rewrite=BLUE, random=PURPLE, reflective=TEAL, halving=ORANGE)
LABELS = dict(baseline="Baseline", rewrite="Rewrite", random="Random",
              reflective="Reflective", halving="Halving")
W, H = 13+1/3, 7.5
dest = Path("presentation")
out = Path("results")
deck = Presentation()
deck.slide_width, deck.slide_height = inch(W), inch(H)
deck.core_properties.author = "Prompt Optimization Lab"
deck.core_properties.title = "Автоматическая оптимизация промптов при ограниченном бюджете"
deck.core_properties.subject = "ИТМО · Машинное обучение · 2026"
deck.core_properties.comments = "Подготовлено с использованием ИИ. Источники и протокол в репозитории."


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def col(hexcolor): return RGBColor.from_string(hexcolor)


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    item = slide.shapes.add_shape(shape, inch(x), inch(y), inch(w), inch(h))
    item.fill.solid()
    item.fill.fore_color.rgb = col(fill)
    item.line.fill.background()
    item.shadow.inherit = False
    return item


def txt(slide, x, y, w, h, content, size=18, color=INK, bold=False, align="left",
        family="Arial", anchor=MSO_ANCHOR.MIDDLE):
    item = slide.shapes.add_textbox(inch(x), inch(y), inch(w), inch(h))
    frame = item.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_top = frame.margin_right = frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    for i, line in enumerate(str(content).split("\n")):
        p = frame.paragraphs[0] if not i else frame.add_paragraph()
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = 1.08
        p.alignment = {"left":PP_ALIGN.LEFT, "center":PP_ALIGN.CENTER, "right":PP_ALIGN.RIGHT}[align]
        run = p.add_run()
        run.text = line
        run.font.name = family
        run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, col(color)
    return item


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def page(index, section, title=None, dark=False):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = col(INK if dark else WHITE)
    fg, sub = (MINT, "D0DCE7") if dark else (TEAL, DIM)
    rect(s, .64, .39, .13, .13, fg)
    txt(s, .88, .29, 9.5, .32, section.upper(), 11, fg, True)
    txt(s, 10.15, .29, 2.45, .32, "ИТМО  /  ML  2026", 11, sub, True, "right")
    if title:
        txt(s, .64, .77, 12.02, .72, title, 30, WHITE if dark else INK, True)
    rect(s, .64, 6.92, 12, .012, "304760" if dark else "D9E1E9")
    txt(s, .64, 6.99, 10.1, .24, "PROMPT OPTIMIZATION LAB     /     QWEN2.5 1.5B     /     CPU", 9.6, sub, True)
    txt(s, 11.46, 6.98, 1.15, .26, f"{index:02}   /   14", 10.5, sub, True, "right")
    return s


def flag(s, x, y, n, accent=TEAL):
    rect(s, x, y, .46, .46, accent, MSO_SHAPE.OVAL)
    txt(s, x, y, .46, .46, n, 14, WHITE, True, "center")


def pct(v, places=1):
    return f"{100*v:.{places}f}".replace(".", ",") + "%"


def pp(v):
    return f"{100*v:+.1f}".replace(".", ",").replace("-", "−")


def num(n):
    return f"{int(n):,}".replace(",", " ")


def box(s, x, y, w, h, top, body, tint=SOFT, color=TEAL):
    rect(s, x,y,w,h,tint)
    txt(s,x+.24,y+.12,w-.48,.45,top,15,color,True)
    txt(s,x+.24,y+.57,w-.48,h-.71,body,17,INK)


def start():
    s = page(1, "Машинное обучение   /   Курсовая работа", dark=True)
    txt(s,.67,1.04,11.8,1.85,"Стоит ли тратить бюджет\nна оптимизацию промпта?",40,WHITE,True)
    txt(s,.69,3.15,11.89,1.06,"Сравнительный анализ методов автоматической оптимизации промптов\nдля повышения точности выполнения инструкций языковыми моделями\nпри ограниченном вычислительном бюджете",17,"D8E3EF")
    rect(s,.69,4.79,11.84,.025,"38536D")
    for x, number, title in [(.69,"5","методов"),(4.05,"84","задания на Test"),(8.16,"208","вызовов на поиск")]:
        txt(s,x,4.98,3.7,.67,number,33,MINT,True)
        txt(s,x,5.67,3.7,.36,title,15,WHITE)
    txt(s,.69,6.37,10,.35,"Сергей Жуковский     /     Университет ИТМО     /     2026",13,WHITE,True)

    s = page(2,"Проблема","Один пробел может испортить ответ")
    txt(s,.66,1.72,12,.87,"Даны два слова: red, blue. Запишите их в обратном порядке,\nзаглавными буквами, через запятую без пробелов.",21,INK)
    for x, value, heading, body, tint, color in [
        (.65,"BLUE, RED","2 из 3 правил","Порядок и регистр верны.\nПосле запятой остался пробел.", WARM, ORANGE),
        (6.77,"BLUE,RED","3 из 3 правил","Строку можно передать дальше\nбез дополнительной очистки.", TINT, TEAL)]:
        rect(s,x,2.95,5.84,2.53,tint)
        txt(s,x+.30,3.12,5.2,.72,value,29,color,True,family="Consolas")
        txt(s,x+.30,3.98,5.2,.35,heading,17,color,True)
        txt(s,x+.30,4.46,5.2,.75,body,16.3,INK)
    txt(s,.66,5.94,12,.6,"Можно ли улучшить общую инструкцию, не меняя веса модели?",21,INK,True)

    s = page(3,"Предшествующие работы","Из каких идей собран эксперимент")
    for j,(year,paper,how,ours) in enumerate([
        ("2022","APE", "LLM предлагает разные инструкции", "Независимые варианты"),
        ("2023","ProTeGi", "Разбор ошибок направляет правку", "Три счётчика + два примера"),
        ("2025","GEPA", "Рефлексия по траекториям работы", "История и сохранение лидера"),
        ("2026","BudgetAPO", "Сравнение на общем наборе задач", "Одинаковая панель Train")]):
        y=2.2+1.00*j
        rect(s,.66,y-.04,11.94,.014,"DDE5ED")
        txt(s,.71,y+.08,.98,.53,year,15,DIM,True)
        txt(s,1.70,y+.08,2.08,.53,paper,18,TEAL,True)
        txt(s,3.80,y+.05,4.62,.65,how,15.7)
        txt(s,8.52,y+.05,4,.65,ours,15.7,INK,True)
    txt(s,.71,1.63,3.0,.38,"ИСТОЧНИК",12,DIM,True)
    txt(s,3.8,1.63,4.5,.38,"ОСНОВНАЯ ИДЕЯ",12,DIM,True)
    txt(s,8.52,1.63,4,.38,"В НАШЕМ ПРОЕКТЕ",12,DIM,True)
    txt(s,.67,6.25,12,.37,"Reflective – упрощённый поиск с одним родителем. Это не реализация GEPA.",15,TEAL,True)

    s = page(4,"Постановка","Одна инструкция для всех запросов")
    rect(s,.66,1.85,11.94,1.49,INK)
    txt(s,.98,2.02,11.1,.56,"Q(p) → max     при     C ≤ 208 вызовов",28,MINT,True)
    txt(s,1.00,2.72,11.1,.36,"p – текст системной инструкции.  Веса модели и пользовательский запрос фиксированы.",15.4,WHITE)
    box(s,.66,3.68,5.8,1.85,"TSR  /  основная метрика","Доля задач, где верны сразу формат, регистр и последовательность слов.",TINT)
    box(s,6.72,3.68,5.88,1.85,"ILA  /  диагностика","Доля верных отдельных проверок. Позволяет различать частичные успехи.")
    txt(s,.67,5.85,11.96,.79,"Главная гипотеза: инструкция после разбора ошибок повышает TSR\nна новых запросах относительно исходной инструкции.",18,INK,True)

    s = page(5,"Данные и пилот","192 запроса и три локальные модели")
    txt(s,.67,1.72,11.9,.45,"FormatLab  /  сгенерированные английские задания, 2–3 слова, шесть форматов",17,INK,True)
    x=.68
    for split,n,w,color in [("Pilot",12,1.58,GRAY),("Train",60,3.40,BLUE),("Validation",36,2.04,PURPLE),("Test",84,4.76,TEAL)]:
        rect(s,x,2.4,w,.85,color)
        txt(s,x,2.4,w,.85,f"{split}  {n}",15,WHITE,True,"center")
        x+=w+.05
    txt(s,.68,3.40,11.9,.49,"Между выборками меняются формулировки и словари. Типы проверок остаются общими.",15,DIM)
    for j,name in enumerate(["q25-small","q25","q3"]):
        d=read(out/"metrics"/f"pilot-{name}.json")
        y=4.15+j*.73
        tag={"q25-small":"Qwen2.5 0.5B · Q4", "q25":"Qwen2.5 1.5B · Q4", "q3":"Qwen3 0.6B · Q8"}[name]
        summary={"q25-small":"После правки тоже 0 из 12", "q25":"Осмысленная правка, после неё 3 из 12", "q3":"Редактор вернул исходный текст"}[name]
        if name=="q25": rect(s,.68,y,11.87,.69,TINT)
        txt(s,.86,y,3.10,.68,tag,15.7,INK,name=="q25")
        txt(s,3.91,y,1.30,.68,f"{d['baseline']['successes']} / 12",16,TEAL,True)
        txt(s,5.12,y,2.07,.68,f"{d['baseline']['seconds_per_task']:.2f} с / ответ".replace(".",","),15,DIM)
        txt(s,7.15,y,5.22,.68,summary,15.3,INK,name=="q25")

    s = page(6,"Архитектура","Как модель исправляет инструкцию")
    nodes=[("01","Target LLM","Отвечает на запросы\nиз Train"),("02","Проверки","Считают нарушения\nтрёх правил"),
           ("03","Optimizer LLM","Предлагает новый\nсистемный текст"),("04","Оценка","Сравнивает вариант\nс лидером")]
    for j,(idx,label,body) in enumerate(nodes):
        x=.66+3.03*j
        rect(s,x,1.93,2.81,2.64,TINT if j in (0,2) else SOFT)
        flag(s,x+.2,2.16,idx)
        txt(s,x+.19,2.87,2.5,.41,label,17.4,INK,True)
        txt(s,x+.19,3.39,2.46,.86,body,14.4,INK)
        if j<3: txt(s,x+2.75,2.96,.35,.4,"›",22,DIM,True,"center")
    rect(s,.67,4.82,11.89,.71,INK)
    txt(s,.84,4.82,11.55,.71,"Повтор до 4 раз   →   2 финалиста на Validation   →   фиксация   →   Test",17,WHITE,True,"center")
    txt(s,.68,5.91,11.95,.61,"Обе роли выполняет Qwen2.5 1.5B. Оценку выставляет программа, а не другая LLM.",16.6,DIM)

    s = page(7,"Сравнение","Пять способов выбрать инструкцию")
    lines=[("baseline","Обычная системная инструкция","0"),("rewrite","Однократная перезапись без данных","1"),
           ("random","Четыре независимых предложения и выбор","208"),
           ("reflective","Четыре правки по примерам ошибок лидера","208"),
           ("halving","Те же предложения, что у Random, с ранним отсевом","208")]
    for x,w,label in [(.8,2.3,"МЕТОД"), (3.17,7.5,"КАК ПОЛУЧАЕМ ТЕКСТ"),(10.73,1.66,"ВЫЗОВЫ")]:
        txt(s,x,1.69,w,.42,label,11.5,DIM,True,"right" if x>10 else "left")
    for j,(method,how,cap) in enumerate(lines):
        y=2.20+j*.75
        if j%2==0: rect(s,.68,y,11.89,.72,SOFT)
        rect(s,.68,y,.07,.72,COLORS[method])
        txt(s,.87,y,2.23,.72,LABELS[method],17.5,COLORS[method],True)
        txt(s,3.17,y,7.55,.72,how,16.2)
        txt(s,10.8,y,1.54,.72,cap,18,INK,True,"right")
    txt(s,.68,6.13,11.9,.44,"Вызовы включают генерацию кандидатов и отбор. Применение на Test считается отдельно.",15,DIM)

    s = page(8,"Бюджет","96 проверок кандидатов: как их потратить?")
    for y, title, desc, value, color, tint in [
        (1.86,"Random  /  поровну","Все четыре кандидата решают по 24 задачи.","4 × 24 = 96",PURPLE,"EEE9F8"),
        (3.45,"Halving  /  ранний отсев","Сначала по 12 задач, затем ещё по 24 для двух лидеров.","4 × 12 + 2 × 24 = 96",TEAL,TINT)]:
        rect(s,.66,y,11.96,1.36,tint)
        txt(s,.92,y+.1,6.95,.50,title,18.3,color,True)
        txt(s,.92,y+.59,7.05,.59,desc,15.4)
        txt(s,8.12,y+.14,4.17,1.05,value,22,color,True,"right")
    txt(s,.70,5.15,11.92,.47,"Полный лимит: 36 контрольных + 4 генерации + 96 проверок + 72 на отбор = 208.",17.1,INK,True)
    txt(s,.70,5.84,11.92,.65,"Риск отсечения реален: будущий победитель Random получил 2/12 на первом раунде\nи не прошёл во второй раунд Halving.",15.7,DIM)
def finish():
    data = read(out/"metrics"/"summary.json")
    q = {(r["method"],r["split"]):r for r in data["scores"]}
    costs = {(r["method"],r["phase"]):r for r in data["costs"]}
    comparisons = {(r["method"],r["reference"]):r for r in data["comparisons"]}
    first = comparisons["reflective","baseline"]
    second = comparisons["reflective","random"]
    best = max(LABELS,key=lambda m:q[m,"test"]["tsr"])
    top = [LABELS[m] for m in LABELS if q[m,"test"]["tsr"] == q[best,"test"]["tsr"]]
    s = page(9,"Результаты","Random: 16 полных успехов против 14 у baseline")
    txt(s,.7,1.66,11.92,.49,"Независимый Test  /  по 84 запроса для каждой замороженной инструкции",16,DIM)
    peak = max(q[m,"test"]["successes"] for m in LABELS)
    for i, method in enumerate(LABELS):
        row=q[method,"test"]
        y=2.38+.71*i
        txt(s,.73,y,1.84,.5,LABELS[method],16.2,INK,True)
        rect(s,2.60,y+.065,6.8*row["successes"]/max(peak,1),.37,COLORS[method])
        txt(s,9.46,y,1.55,.5,f"{row['successes']} / 84",16.5,DIM,False,"right")
        txt(s,11.20,y,1.30,.5,pct(row["tsr"]),18,COLORS[method],True,"right")
    rect(s,.69,6.10,11.91,.54,TINT)
    txt(s,.88,6.1,11.54,.54,
        f"Reflective относительно Baseline: {pp(first['delta'])} п.п.     /     относительно Random: {pp(second['delta'])} п.п.",
        15.7,TEAL,True,"center")

    s = page(10,"Цена перебора","На Train лидер не превысил 6 из 24")
    txt(s,.72,1.64,11.81,.47,"Лучший TSR на общей панели до отбора по Validation. Линии двух методов совпадают.",15.7,DIM)
    rect(s,.73,2.33,6.08,3.54,SOFT)
    txt(s,.96,2.46,5.60,.56,"Random  /  Reflective",17,INK,True)
    traj=[r for r in data["trajectories"] if r["method"]=="random"]
    rect(s,1.24,3.79,4.90,.04,TEAL)
    for j,dot in enumerate(traj):
        x=1.24+1.225*j
        rect(s,x-.084,3.725,.17,.17,TEAL,MSO_SHAPE.OVAL)
        txt(s,x-.39,3.19,.8,.40,pct(dot["tsr"],0),14,TEAL,True,"center")
        txt(s,x-.36,4.0,.73,.43,dot["calls"],13.5,DIM,True,"center")
    txt(s,1.01,4.78,5.49,.62,"Вызовы до проверки финалистов",14.6,DIM,False,"center")
    for x,w,title in [(7.21,1.97,"ПОИСК"),(9.26,1.64,"ТОКЕНЫ"),(11.02,1.45,"ВРЕМЯ")]:
        txt(s,x,2.49,w,.35,title,11.5,DIM,True, "left" if x<9 else "right")
    for i,m in enumerate(["random","reflective","halving"]):
        c=costs[m,"search"]
        y=3.10+.76*i
        txt(s,7.21,y,2.01,.50,LABELS[m],15.7,COLORS[m],True)
        txt(s,9.26,y,1.64,.50,num(c["tokens"]),16,INK,True,"right")
        txt(s,11.02,y,1.45,.50,f"{c['seconds']:.0f} с",16,INK,True,"right")
    txt(s,7.19,5.38,5.25,.42,"Все расходы включают отбор.",14,DIM)
    txt(s,.71,6.15,11.85,.49,"Равный лимит вызовов не гарантирует равную длину контекста и время генерации.",16.5,INK,True)

    s = page(11,"Разбор ошибок","Что изменилось в отдельных ответах")
    txt(s,.69,1.70,11.93,.48,"Число нарушений на Test. В одном ответе могут одновременно нарушаться несколько правил.",15,DIM)
    for x,w,label in [(.75,2,"МЕТОД"),(2.84,1.42,"ФОРМАТ"),(4.32,1.46,"СЛОВА"),(5.89,1.45,"РЕГИСТР")]:
        txt(s,x,2.40,w,.38,label,11.4,DIM,True,"left" if x<2 else "center")
    for i,m in enumerate(LABELS):
        row=q[m,"test"]
        y=2.90+i*.60
        txt(s,.77,y,2.0,.50,LABELS[m],15.2,COLORS[m],True)
        for j,k in enumerate(["bad_format","bad_sequence","bad_case"]):
            x=2.86+j*1.52
            rect(s,x,y,1.41,.50,TINT if row[k]<42 else SOFT)
            txt(s,x,y,1.41,.50,row[k],15.5,INK,True,"center")
    rect(s,7.75,2.42,4.8,3.47,INK)
    txt(s,8.0,2.6,4.21,.53,"Reflective против Baseline",15.8,WHITE,True)
    for y,key,title in [(3.27,"improved","исправлено"),(4.50,"regressed","испорчено")]:
        txt(s,8.00,y,1.3,.82,first[key],32,MINT,True)
        txt(s,9.19,y,3.00,.82,title,17,WHITE)
    txt(s,.71,6.15,11.88,.5,"«Слова» – состав и порядок без учёта регистра. Формат проверяется отдельно.",15.2,DIM)

    s = page(12,"Выводы и ограничения","Насколько устойчив результат?")
    rect(s,.64,1.75,11.97,1.68,INK)
    txt(s,.92,1.96,3.40,.73,pp(first["delta"])+" п.п.",29,MINT,True)
    txt(s,.93,2.78,3.84,.34,"Reflective − Baseline",14,WHITE,True)
    txt(s,4.98,1.95,7.15,.66,
        f"[{pp(first['block_lo'])}; {pp(first['block_hi'])}] п.п.",26,WHITE,True)
    txt(s,4.99,2.78,7.24,.34,"95% парный bootstrap по 7 блокам формулировок",14,WHITE)
    title="Различие неустойчиво" if first["block_lo"]<=0<=first["block_hi"] else "Направление в этом прогоне"
    support="Интервал включает ноль. Одного прогона недостаточно для общего вывода." if first["block_lo"]<=0<=first["block_hi"] else "Интервал не включает ноль, но оценён всего на семи блоках и при одном seed."
    box(s,.65,3.79,5.83,1.76,title,support,TINT)
    box(s,6.74,3.79,5.87,1.76,"Границы переноса","На Qwen3 без нового поиска: 12/84 у Reflective против 14/84 у baseline.")
    txt(s,.70,5.93,11.90,.56,"Следующий шаг: повторить поиск с разными seed и новым набором форматов.",17,INK,True)

    s = page(13,"Обсуждение",dark=True)
    txt(s,.69,1.24,12.0,1.20,"Спасибо за внимание",41,WHITE,True)
    txt(s,.71,2.78,11.77,1.33,"Бюджет можно зафиксировать заранее.\nПользу поиска нужно проверить на новых задачах.",23,MINT,True)
    rect(s,.71,4.57,11.70,.022,"39546D")
    txt(s,.74,4.96,11.7,.58,"В репозитории:  исходные ответы  /  история отбора  /  проверки  /  графики",16,WHITE)
    txt(s,.74,5.71,11.71,.78,"Код, исследовательский цикл и материалы подготовлены с помощью ИИ.\nВ пилоте сравнивались три локальные модели. В основной серии использована Qwen2.5 1.5B.",13,"D5E4F0")

    s = page(14,"Источники","Основные работы и материалы")
    lines=[
        ("Zhou Y. и др.  ·  2022","Large Language Models Are Human-Level Prompt Engineers","2211.01910"),
        ("Pryzant и др.  ·  2023","Automatic Prompt Optimization with “Gradient Descent” and Beam Search","2305.03495"),
        ("Zhou J. и др.  ·  2023","Instruction-Following Evaluation for Large Language Models","2311.07911"),
        ("Agrawal и др.  ·  2025","GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning","2507.19457"),
        ("Pyatkin и др.  ·  2025","Generalizing Verifiable Instruction Following","2507.02833"),
        ("Liu и др.  ·  2026","How Should a Prompt Optimizer Spend a Tight Budget? BudgetAPO with Noise-Adaptive Evaluation","2610.05671")]
    for j,(who,name,ident) in enumerate(lines):
        y=1.75+j*.702
        rect(s,.70,y,11.85,.013,"D9E1E9")
        txt(s,.72,y+.01,2.88,.65,who,13,TEAL,True)
        txt(s,3.62,y+.015,7.22,.65,name,12.5)
        item=txt(s,10.94,y+.015,1.62,.65,ident,12.4,BLUE,True,"right")
        item.text_frame.paragraphs[0].runs[0].hyperlink.address="https://arxiv.org/abs/"+ident
    txt(s,.74,6.08,11.82,.54,"Полная библиография: docs/references.bib    /    Веса и SHA-256: configs/models.json",14.0,DIM,True)


if __name__ == "__main__":
    start()
    finish()
    recording = (dest / "defense_notes.md").read_text(encoding="utf-8")
    speech = recording.split("## Вопросы")[0]
    sections = re.split(r"^### \d+\..*\n", speech, flags=re.MULTILINE)[1:]
    if len(sections) != len(deck.slides):
        raise ValueError(f"{len(sections)} blocks of notes for {len(deck.slides)} slides")
    for slide, text in zip(deck.slides, sections):
        note(slide, text.strip())
        for shape in slide.shapes:
            assert min(shape.left, shape.top) >= 0
            assert shape.left+shape.width <= deck.slide_width+10
            assert shape.top+shape.height <= deck.slide_height+10
    deck.save(dest / "prompt-optimization-lab.pptx")
