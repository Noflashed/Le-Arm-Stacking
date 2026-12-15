#include <cassert>
#include "../CubeProbe/StackPlan.h"
int main() {
  StackPlan p;
  assert(!p.observe(1,49) && !p.observe(1,101));
  assert(!p.observe(1,70) && !p.observe(2,70));
  assert(!p.observe(2,50) && p.observe(2,100));
  assert(!p.confirm(false,2) && p.confirm(true,2));
  assert(!p.confirm(true,2) && p.nextSupportHeight(23.5f)==23.5f);
  for (int i=0;i<6;++i) assert(!p.observe(2,75));
  for (int i=0;i<3;++i) assert(!p.observe(0,0));
  assert(!p.observe(3,80) && !p.observe(3,80) && p.observe(3,80));
  assert(p.confirm(true,2) && p.layers==2);
  for (int i=0;i<3;++i) p.observe(0,0);
  assert(!p.confirm(true,2));
}
