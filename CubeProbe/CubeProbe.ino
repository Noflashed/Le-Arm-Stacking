// ESP32 sensor test. Use the support files from LeArm AI lesson 7.2.2.
// No servo commands. The operator simulates each successful placement.
#include "Config.h"
#include "Hiwonder.hpp"
#include "Robot_arm.hpp"
#include "IIC.hpp"
#include "WonderMV.hpp"
#include "Ultrasound.hpp"
#include "StackPlan.h"

constexpr float pieceHeightMm = 0; // Enter the measured cube edge in mm.
constexpr int layerLimit = 2;
IIC bus;
WonderMV camera;
Ultrasound ranger;
StackPlan plan;

void setup() {
  delay(1000);
  pinMode(IO_BLE_CTL, OUTPUT);
  digitalWrite(IO_BLE_CTL, LOW);
  Serial.begin(9600);
  bus.init();
  camera.init(&bus);
  ranger.init(&bus);
  Serial.println("Dry run. Send p to simulate placement, r to reset.");
}

void loop() {
  MV_RESULT_ST reading = {};
  camera.get_result(COLOR_REG, &reading);
  int mm = ranger.GetDistance();
  bool candidate = plan.observe(reading.id, mm);
  while (Serial.available()) {
    int input = Serial.read();
    if (input == 'r') {
      plan = StackPlan{};
      candidate = false;
    }
    if (input == 'p' && plan.confirm(candidate, layerLimit))
      Serial.println("Simulated placement recorded");
  }
  Serial.print("colour=");
  Serial.print((int)reading.id);
  // The lesson 7.2 WonderMV colour result includes the detected blob centre.
  Serial.print(" pixel_x=");
  Serial.print((int)reading.x);
  Serial.print(" pixel_y=");
  Serial.print((int)reading.y);
  Serial.print(" range_mm=");
  Serial.print(mm);
  Serial.print(" simulated_layers=");
  Serial.print(plan.layers);
  if (plan.layers >= layerLimit) Serial.println(" COMPLETE (r to reset)");
  else if (plan.waitingForClear) Serial.println(" Remove cube from view");
  else if (!candidate) Serial.println(" Searching");
  else {
    Serial.print(" Candidate (p to simulate) support_mm=");
    if (pieceHeightMm > 0) Serial.println(plan.nextSupportHeight(pieceHeightMm));
    else Serial.println("set pieceHeightMm");
  }
  delay(250);
}
