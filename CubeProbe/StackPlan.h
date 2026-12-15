#pragma once

struct StackPlan {
  int layers = 0;
  int previous = 0;
  int consecutive = 0;
  bool waitingForClear = false;

  // A colour and an echo can come from different objects. Use one test piece.
  bool observe(int colour, int mm) {
    if (waitingForClear) {
      consecutive = colour == 0 ? consecutive + 1 : 0;
      if (consecutive >= 3) *this = cleared();
      return false;
    }
    if (colour < 1 || colour > 3 || mm < 50 || mm > 100) {
      previous = consecutive = 0;
      return false;
    }
    consecutive = previous == colour ? consecutive + 1 : 1;
    previous = colour;
    return consecutive >= 3;
  }

  bool confirm(bool candidate, int limit) {
    if (!candidate || waitingForClear || layers >= limit) return false;
    ++layers;
    waitingForClear = true;
    consecutive = 0;
    return true;
  }

  float nextSupportHeight(float pieceHeight) const {
    return layers * pieceHeight;
  }

 private:
  StackPlan cleared() const {
    StackPlan fresh;
    fresh.layers = layers;
    return fresh;
  }
};
