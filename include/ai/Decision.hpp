#pragma once

enum class Action {
    Idle,

    Talk,
    Ask,

    Think,

    Remember,
    Recall,

    Generate,

    Command,

    Move,
    Look,

    Explore,

    Stop
};

enum class Intent {
    Greeting,
    Question,
    Statement,
    Command,
    Memory,
    Unknown
};


struct Decision {
    Action action;
    Intent intent;
    double score;
};