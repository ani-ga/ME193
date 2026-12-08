// MCU (STM32) side of the Soundtrack Bot. It does the physical things; Python decides WHEN.
// Stage 1b: LED matrix + mic-arm servo + MPU-6050 with a 100 Hz complementary filter and a
// stabilizer that keeps the mic level when the board is tilted.
//
//   draw(bytes)        show one frame on the 8 x 13 LED matrix (1 byte/pixel, brightness 0-7)
//   clear()            blank the matrix
//   arm_target(deg)    move the mic arm toward deg (clamped to 20-160, speed-limited here)
//   arm_angle()        where the arm is right now (deg)
//   read_pitch10() / read_roll10() / read_yaw10()   FILTERED angles, tenths of a degree
//   read_rollacc10() / read_rollgyro10()   roll from the accelerometer alone / gyro alone (for the chart)
//   shake_count()      number of shakes detected since boot
//   zero_roll()        board level and still: that pose becomes roll = 0; also measures gyro bias (1 s)
//   stab_on(0/1), stab_pause(0/1), stab_gain10(k*10), set_alpha1000(alpha*1000)
//
// Filter:  angle = alpha*(angle + gyro_rate*dt) + (1-alpha)*accel_angle   (gyro short term,
// accelerometer long term). Stabilizer: arm target = 90 - k * filtered roll.
// Yaw is the gyro integrated over time, so it drifts: the MPU-6050 has no magnetometer.
#include <Servo.h>
#include <Wire.h>
#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>
#include <math.h>
#include <vector>

// ---- config ----
const int PIN_SERVO = 9;
const int ARM_MIN = 20, ARM_MAX = 160;      // hard limits, whatever Python sends
const float ARM_MAX_STEP = 2.0;             // degrees per 10 ms tick = 200 deg/s
const float SHAKE_THRESHOLD_G = 1.2;        // |accel magnitude - 1 g| above this = a shake
const unsigned long SHAKE_LOCKOUT_MS = 600; // one shake is counted once
const uint8_t MPU_ADDR = 0x68;
const float ACCEL_SCALE = 1.0 / 16384.0;    // +-2 g
const float GYRO_SCALE = 1.0 / 131.0;       // +-250 deg/s
const float DT = 0.01;                      // loop period, seconds
// Roll is measured relative to a "level" orientation. zero_roll() makes the current pose level,
// so it doesn't matter how the sensor is mounted. wrap180 keeps angles in -180..180.
float wrap180(float a) {
  while (a > 180) a -= 360;
  while (a < -180) a += 360;
  return a;
}

Servo servo;
Arduino_LED_Matrix matrix;

float armNow = 90, armGoal = 90;
int lastWritten = -1;
const float STAB_DEADBAND_DEG = 1.5;        // stabilizer ignores changes smaller than this
volatile int pitch10 = 0, roll10 = 0, yaw10 = 0;
volatile int rollAcc10 = 0, rollGyro10 = 0;
volatile int shakes = 0;
float yaw = 0;
float pitchF = 0, rollF = 0, rollGyroOnly = 0;   // filtered pitch/roll; roll from gyro alone
float alpha = 0.98;
float gyroBiasX = 0, gyroBiasZ = 0;              // measured at rest by zero_roll()
int calSamples = 0;                              // > 0 while measuring the bias
float calSumX = 0, calSumZ = 0;
const int CAL_TOTAL = 100;                       // 1 s at 100 Hz
float rollOffset = 0, rollRaw = 0;                // rollRaw = roll from gravity before the offset
bool filterStarted = false;
bool stabOn = false, stabPaused = false;
float stabGain = 1.0;                            // use a negative gain if the mic tilts the wrong way
unsigned long lastShakeMs = 0, nextTick = 0;

// ---- Bridge functions ----
void draw(std::vector<uint8_t> frame) {
  if (frame.size() >= 104) matrix.draw(frame.data());
}
void clear_matrix() { matrix.clear(); }

void arm_target(int deg) { armGoal = constrain(deg, ARM_MIN, ARM_MAX); }
int arm_angle() { return (int)(armNow + 0.5); }
int read_pitch10() { return pitch10; }
int read_roll10() { return roll10; }
int read_yaw10() { return yaw10; }
int read_rollacc10() { return rollAcc10; }
int read_rollgyro10() { return rollGyro10; }
int shake_count() { return shakes; }
// Call with the board level AND still: it becomes roll = 0, and 1 s of gyro readings give the bias.
void zero_roll() { rollOffset = rollRaw; calSumX = calSumZ = 0; calSamples = CAL_TOTAL; }
void stab_on(int on) { stabOn = (on != 0); }
void stab_pause(int p) { stabPaused = (p != 0); }   // Python pauses it during named moves
void stab_gain10(int g10) { stabGain = g10 / 10.0; }
void set_alpha1000(int a1000) { alpha = constrain(a1000, 0, 1000) / 1000.0; }

// ---- IMU ----
int16_t readWord() {
  int hi = Wire.read();
  int lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

void updateImu() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);                         // first of 14 data registers
  Wire.endTransmission(false);
  Wire.requestFrom((int)MPU_ADDR, 14, true);
  if (Wire.available() < 14) return;

  float ax = readWord() * ACCEL_SCALE;
  float ay = readWord() * ACCEL_SCALE;
  float az = readWord() * ACCEL_SCALE;
  readWord();                               // temperature, unused
  float gx = readWord() * GYRO_SCALE;       // deg/s about x: changes roll
  float gy = readWord() * GYRO_SCALE;       // deg/s about y: changes pitch
  float gz = readWord() * GYRO_SCALE;       // deg/s about z: changes yaw

  if (calSamples > 0) {                      // zero_roll() is measuring the gyro bias
    calSumX += gx;
    calSumZ += gz;
    if (--calSamples == 0) {
      gyroBiasX = calSumX / CAL_TOTAL;
      gyroBiasZ = calSumZ / CAL_TOTAL;
      filterStarted = false;                 // restart the filter and yaw from rest
      yaw = 0;
    }
  }
  gx -= gyroBiasX;
  gz -= gyroBiasZ;

  // Tilt from gravity alone (true on average, but noisy). Axis signs depend on how the
  // sensor is mounted; if the filtered angle fights the accelerometer, flip a gyro sign.
  float pitchAcc = atan2(-ax, sqrt(ay * ay + az * az)) * 180.0 / PI;
  rollRaw = atan2(ay, az) * 180.0 / PI;
  float rollAcc = wrap180(rollRaw - rollOffset);

  if (!filterStarted) {                      // start from the accelerometer's answer
    pitchF = pitchAcc;
    rollF = rollAcc;
    rollGyroOnly = rollAcc;
    filterStarted = true;
  }
  // Complementary filter: trust the gyro over short times, the accelerometer over long times.
  pitchF = alpha * (pitchF + gy * DT) + (1 - alpha) * pitchAcc;
  rollF = alpha * (rollF + gx * DT) + (1 - alpha) * rollAcc;
  rollGyroOnly += gx * DT;                   // gyro alone: smooth but drifts (for the chart)

  pitch10 = (int)(pitchF * 10);
  roll10 = (int)(rollF * 10);
  rollAcc10 = (int)(rollAcc * 10);
  rollGyro10 = (int)(rollGyroOnly * 10);

  yaw += gz * DT;                           // gyro integration: drifts over time
  yaw10 = (int)(yaw * 10);

  // Shake = total acceleration far from 1 g (at rest it is exactly gravity).
  float mag = sqrt(ax * ax + ay * ay + az * az);
  if (fabs(mag - 1.0) > SHAKE_THRESHOLD_G && millis() - lastShakeMs > SHAKE_LOCKOUT_MS) {
    shakes++;
    lastShakeMs = millis();
  }
}

// ---- Servo: move toward the goal at a limited speed ----
void updateArm() {
  if (stabOn && !stabPaused) {              // stabilizer: lean against the tilt
    float wanted = constrain(90 - stabGain * rollF, ARM_MIN, ARM_MAX);
    if (fabs(wanted - armGoal) >= STAB_DEADBAND_DEG) armGoal = wanted;   // ignore sensor noise
  }
  float diff = armGoal - armNow;
  if (diff > ARM_MAX_STEP) diff = ARM_MAX_STEP;
  if (diff < -ARM_MAX_STEP) diff = -ARM_MAX_STEP;
  armNow += diff;
  int angle = (int)(armNow + 0.5);
  if (angle != lastWritten) {               // only touch the servo when the angle really changes
    servo.write(angle);
    lastWritten = angle;
  }
}

void setup() {
  Wire.begin();
  Wire.beginTransmission(MPU_ADDR);         // wake the MPU-6050 (it starts asleep)
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);

  servo.attach(PIN_SERVO);
  servo.write(90);

  matrix.begin();
  matrix.setGrayscaleBits(3);
  matrix.clear();

  Bridge.begin();
  Bridge.provide("draw", draw);
  Bridge.provide("clear", clear_matrix);
  Bridge.provide("arm_target", arm_target);
  Bridge.provide("arm_angle", arm_angle);
  Bridge.provide("read_pitch10", read_pitch10);
  Bridge.provide("read_roll10", read_roll10);
  Bridge.provide("read_yaw10", read_yaw10);
  Bridge.provide("shake_count", shake_count);
  Bridge.provide("read_rollacc10", read_rollacc10);
  Bridge.provide("read_rollgyro10", read_rollgyro10);
  Bridge.provide("zero_roll", zero_roll);
  Bridge.provide("stab_on", stab_on);
  Bridge.provide("stab_pause", stab_pause);
  Bridge.provide("stab_gain10", stab_gain10);
  Bridge.provide("set_alpha1000", set_alpha1000);
  nextTick = millis();
}

void loop() {
  if (millis() < nextTick) return;          // fixed 100 Hz tick
  nextTick += 10;
  updateImu();
  updateArm();
}
