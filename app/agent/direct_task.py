import re
from datetime import date, timedelta

from app.errors import AppError
from app.schemas import TaskCreate

ABSOLUTE_DATE = re.compile(
    r"^(?P<year>\d{4})\s*(?:年\s*(?P<month_cn>\d{1,2})\s*月\s*(?P<day_cn>\d{1,2})\s*[日号]"
    r"|-(?P<month_iso>\d{2})-(?P<day_iso>\d{2})(?!\d))\s*"
)
RELATIVE_DATES = {"今天": 0, "明天": 1, "后天": 2, "大后天": 3}
DIRECT_PREFIX = re.compile(r"^(?:(?:请|帮我)?(?:创建|添加|新建)待办\s*[:：]?\s*|待办\s*[:：]\s*)")
SIMPLE_ACTION = re.compile(r"^(买|购买|提交|领取|缴纳|参加|完成|发送|整理|复习|预约|核对|准备|挑)")
DAY_OF_WEEK = re.compile(r"^(?P<next>下)?(?:周|星期)(?P<day>[一二三四五六日天])\s*")
WEEKDAYS = {day: index for index, day in enumerate("一二三四五六日")}
TASK_SEPARATOR = re.compile(r"[，,；;]\s*(?:并且|然后|同时|还有)\s*|\s*并且\s*")
TASK_INTENT = re.compile(r"^(?:我(?:要|准备|打算|想)|记得|提醒我)\s*")
AMBIGUOUS = re.compile(
    r"[？?！!；;，,\n：:]|\d{1,2}[点时]|上午|下午|早上|晚上|下周|本周|下个月|以后|之前|"
    r"\d+\s*[月天日]|周[一二三四五六日天]|和.*(?:提交|买|领取)|并且|然后|同时|还有|应该|可以|"
    r"今天|明天|后天|不要|别再|不用|根据|依据|按照|如果|还是|有空|能否|怎么|如何|"
    r"是否|需不需要|什么|应遵守|哪些|哪里|多少钱|最佳时间|截止|通知|规定|取消|删除"
)


def parse_direct_task(message: str, today: date) -> TaskCreate | None:
    """Handle unambiguous one-task requests without sending them to a model."""
    text = message.strip().removesuffix("。")
    prefix = DIRECT_PREFIX.match(text)
    if prefix:
        text = text[prefix.end() :]
    if text.startswith("在") and (
        ABSOLUTE_DATE.match(text[1:]) or text[1:].startswith(tuple(RELATIVE_DATES))
    ):
        text = text[1:]
    due_on = None
    if match := ABSOLUTE_DATE.match(text):
        year, month, day = (
            match["year"],
            match["month_cn"] or match["month_iso"],
            (match["day_cn"] or match["day_iso"]),
        )
        try:
            due_on = date(int(year), int(month), int(day))
        except ValueError:
            raise AppError("invalid_task_date", "日期不存在，请更正后再创建待办。", 422) from None
        text = text[match.end() :]
    elif match := DAY_OF_WEEK.match(text):
        weekday = WEEKDAYS[match["day"].replace("天", "日")]
        offset = weekday - today.weekday()
        offset = offset + 7 if match["next"] else offset % 7
        due_on = today + timedelta(days=offset)
        text = text[match.end() :]
    else:
        for word, offset in RELATIVE_DATES.items():
            if text.startswith(word):
                due_on = today + timedelta(days=offset)
                text = text[len(word) :]
                break

    title = TASK_INTENT.sub("", text.strip())
    if not title or len(title) > 160 or AMBIGUOUS.search(title):
        return None
    if not prefix and not (SIMPLE_ACTION.match(title) or due_on):
        return None
    return TaskCreate(title=title, due_on=due_on)


def parse_explicit_tasks(message: str, today: date, *, require_action: bool) -> list[TaskCreate]:
    """Only use the direct route if every stated item can be parsed safely."""
    parts = TASK_SEPARATOR.split(message)
    if len(parts) > 8:
        return []
    tasks = []
    for part in parts:
        task = parse_direct_task(part, today)
        if task is None or (require_action and not SIMPLE_ACTION.match(task.title)):
            return []
        if tasks and task.due_on is None:
            task = task.model_copy(update={"due_on": tasks[-1].due_on})
        tasks.append(task)
    return tasks
