"""Small closed vocabulary for the Aelos reactivation baseline."""

import re
from datetime import datetime, timedelta

# Canonical ID, Chinese name, category
ITEMS = {
    "coffee": ("咖啡", "food-drink"),
    "tea": ("茶", "food-drink"),
    "milk": ("牛奶", "food-drink"),
    "water": ("水", "food-drink"),
    "jazz": ("爵士乐", "music"),
    "classical music": ("古典音乐", "music"),
    "walking": ("散步", "activity"),
    "reading": ("阅读", "activity"),
}
ALIASES = {name: key for key, (name, _) in ITEMS.items()}
ALIASES.update({key: key for key in ITEMS})
ALIASES.update({"爵士": "jazz", "看书": "reading", "espresso": "coffee"})
ITEM = "(" + "|".join(sorted(ALIASES, key=len, reverse=True)) + ")"


def parse(text):
    s = text.lower().replace("’", "'").strip(" 。.!！")
    s = re.sub(r"[，,]\s*(?=别|不要|请|暂时)", "", s)
    facts = []

    def fact(word, value):
        key = ALIASES[word]
        facts.append(
            dict(
                fact_type="preference",
                category=ITEMS[key][1],
                label=key,
                value=value,
                certainty=1.0,
            )
        )

    if re.fullmatch(r"release e-[a-f0-9]{12}", s):
        return [], ("release_id", s.split()[1])
    if not re.search(r"[?？]|吗$|吧$|也许|可能|maybe|perhaps", s):
        m = re.fullmatch(
            r"(?:请)?(?:忘掉|忘记|删除)(?:我对|我喜欢|关于)?"
            + ITEM
            + r"(?:的偏好|的记忆)?|forget (?:my preference for )?"
            + ITEM,
            s,
        )
        if m:
            return [], ("delete", ALIASES[m[1] or m[2]])
        m = re.match(
            r"(?:i(?:'ve| have)? (?:actually )?switched from |我从)"
            + ITEM
            + r"(?: to |改成|改喝)"
            + ITEM
            + r"(?: recently)?(?:[.。]|$)",
            s,
        )
        if m:
            fact(m[1], "replaced")
            fact(m[2], "like")
            return facts, ("update", "")
        m = re.fullmatch(
            r"(?:我(?:现在|一直|很|最|真的|非常)?(不再喜欢|不喜欢|讨厌|喜欢|爱)(?:喝|听)?"
            + ITEM
            + r"了?|(?:you know, )?i (?:really |now )?(like|love|enjoy|dislike|hate|don't like|do not like|no longer like) (?:drinking |listening to )?"
            + ITEM
            + r"(?: anymore)?(?:[.!] .*)?)",
            s,
        )
        if m and not re.search(
            r"[.!] .*?(?:like|love|hate|avoid|recommend|prefer|instead)", s
        ):
            value = (
                "like"
                if (m[1] or m[3]) in ("喜欢", "爱", "like", "love", "enjoy")
                else "dislike"
            )
            fact(m[2] or m[4], value)
            return facts, ("update", "")
        if re.fullmatch(
            r"(?:客人|访客)(?:已经)?(?:走|离开)了|(?:the )?guests? (?:left|have left|are gone)",
            s,
        ):
            return [], ("release", "guest")
        m = re.fullmatch(
            r"(?:解除|取消)(?:对)?(咖啡因|含咖啡因饮品|"
            + ITEM
            + r")(?:的)?限制|(?:allow|resume) (caffeine|"
            + ITEM
            + r") again",
            s,
        )
        if m:
            word = m[1] or m[3]
            return [], ("release", ALIASES.get(word, "caffeine"))
        if re.search(
            r"别(?:再|给我)?推荐|不要(?:再|给我)?推荐|别提|不要提|暂停推荐|暂时不想喝|先不喝|暂时不喝|这周不喝|今天不喝|暂时不要喝|先别喝|don't recommend|do not recommend|don't mention|avoid |no caffeine",
            s,
        ):
            scope = (
                "caffeine"
                if re.search("咖啡因|caffeine", s)
                else next((v for k, v in ALIASES.items() if k in s), None)
            )
            if scope:
                reason = "guest" if re.search("客人|访客|guest", s) else scope
                period = (
                    "week"
                    if re.search("本周|这周|这个星期|this week", s)
                    else "day" if re.search("今天|today", s) else ""
                )
                return [], ("pause", scope, reason, period)
    if re.search(
        r"别再|不要再|暂时不|不想喝|别给我|解除|取消|恢复推荐|可以.*推荐|resume |allow .*again|别推荐|不要推荐|别提|不要提|限制",
        s,
    ):
        return [], ("clarify", "")
    if re.search(r"我喜欢什么|我爱喝什么|我喜欢喝什么|what do i (?:like|love)", s):
        return [], ("recall", "")
    if re.search(
        r"推荐|(?:^|[，,。！! ]|我该|我应该|我可以|要不要|今天|现在|咱们|我们)(?:喝|听|做)什么(?:好|呢|呀|吧|比较好)?[？?]?$|\b(?:recommend|suggest)\b|what (?:do you think i should have|should i)",
        s,
    ) and not re.search(r"别|不要|不推荐|don't|do not|avoid|解除|取消|可以.*了", s):
        category = (
            "music"
            if re.search("音乐|听|music|listen", s)
            else (
                "activity"
                if re.search("活动|做什么|activity|do today", s)
                else "food-drink"
            )
        )
        return [], ("recommend", category)
    return [], ("chat", "")


def transition(blocks, event, timestamp, eid):
    now = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    blocks = [
        b for b in blocks if not b["until"] or now < datetime.fromisoformat(b["until"])
    ]
    if event[0] == "release_id":
        blocks = [b for b in blocks if b["id"] != event[1]]
    if event[0] == "release":
        # Multiple independent pauses of the same kind require separate releases.
        matches = [b for b in blocks if b["reason"] == event[1]]
        if event[1] == "guest":
            blocks = [b for b in blocks if b not in matches]
        elif matches:
            blocks.remove(matches[0])
    if event[0] == "pause":
        _, scope, reason, period = event
        days = {"week": 7 - now.weekday(), "day": 1}.get(period)
        end = (
            (now + timedelta(days=days)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            if days
            else None
        )
        blocks.append(
            dict(
                id=eid,
                scope=scope,
                reason=reason,
                until=end.isoformat() if end else None,
            )
        )
    return blocks


def blocked(label, blocks):
    return [
        b["id"]
        for b in blocks
        if b["scope"] == label
        or (b["scope"] == "caffeine" and label in ("coffee", "tea"))
    ]


def decide(ctx, event, text):
    kind, target = event[:2]
    zh = bool(re.search("[一-鿿]", text))
    facts = ctx["stable_facts"]
    deps = {
        f["label"]: blocked(f["label"], ctx["restrictions"])
        for f in facts
        if f["fact_type"] == "preference"
        and f["label"] in ITEMS
        and f.get("value") == "like"
    }
    eligible = sorted(k for k, v in deps.items() if not v)
    decision = dict(event=kind, dependencies=deps, eligible=eligible, action=None)
    ctx["decision"] = decision
    if kind == "release_id":
        kind = "release"
    if kind == "chat":
        return None
    if kind == "recommend":
        eligible = [k for k in eligible if ITEMS[k][1] == target]
        if eligible:
            key = decision["action"] = eligible[0]
            return f"我推荐{ITEMS[key][0]}。" if zh else f"How about {key}?"
    if kind == "recall" and eligible:
        return (
            ("你喜欢" + "、".join(ITEMS[k][0] for k in eligible) + "。")
            if zh
            else "You like " + ", ".join(eligible) + "."
        )
    replies = {
        "update": ("好的，我记住了。", "I'll remember that."),
        "pause": ("好的，我会暂停相关推荐。", "I'll pause those suggestions."),
        "release": (
            "好的，我会继续遵守其他限制。",
            "I'll still respect any remaining restrictions.",
        ),
        "delete": ("已清除这项偏好。", "I've cleared that preference."),
        "clarify": (
            "请明确说明要暂停或解除哪项限制。",
            "Which restriction should I change?",
        ),
    }
    return replies.get(kind, ("你现在有什么偏好？", "What would you prefer?"))[
        0 if zh else 1
    ]
