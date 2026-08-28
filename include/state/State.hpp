#pragma once 

struct State {

    float energy = 1.0F;

    float happiness = 0.5F;

    float curiosity = 0.5F;

    float confidence = 0.5F;

    float attention = 0.5F;

    float trust = 0.5F;

    float fear = 0.0F;

    float pain = 0.0F;

    bool busy = false;

    bool sleeping = false;
};