/*
  Wristband cue receiver: XIAO nRF52840, Bluetooth LE in, six motors in a 2 x 3 grid out.

  The web page (python -m nicetoolbox.live --ui) connects over Bluetooth LE and sends one text
  line per command on the Nordic UART service (NUS). The laptop decides everything about the
  patterns (nicetoolbox/live/cue_matrix.toml): the band only plays what it is sent, so new
  patterns for Panashe to learn need no new firmware.

  Commands, one per line (also from the Arduino Serial Monitor at 115200 baud with the line
  ending set to "Newline"):
    P<dots>:<on>,<off>;<dots>:<on>,<off>;...
        Play a pattern. Each step turns on the motors in <dots> for <on> ms, then all off for
        <off> ms. <dots> is 6 characters, row 1 then row 2, "1" = motor on, for example
        "010000" = cell 12 (row 1, column 2). Up to 16 steps. Patterns that arrive while one is
        playing wait their turn (up to 4), with a short pause between them.
        Example: P010000:200,150;010000:200,0  = two short buzzes on cell 12.
    M<dots>  the current on/off state of every cell (no buzz; kept for "?" and the LED)
    T        test all motors: dots 1 to 6 one after another
    S        test the status motor
    H        heartbeat from the page; after the first one, silence for FAULT_TIMEOUT_MS is a fault
    X        the page is disconnecting on purpose: no fault buzz for this disconnect
    ?        print state
  The band answers each command over Bluetooth with a line such as "ok P" or "err ...".

  Faults (the system stopped without saying so: laptop asleep, page closed, Python crashed):
  three short buzzes on the status motor and a red LED, once per fault.
  LED: blue blinking = waiting for the page, green = connected, red = fault.

  Circuit: one NPN driver channel per motor, as on the breadboard (1k base resistor, 10k base to
  GND, diode across the motor). Dots 1-6 on D0, D1, D3, D4, D5, D8; status motor on D9. Motors
  that are not wired yet simply do nothing.

  Arduino IDE: board "Seeed nRF52 Boards > Seeed XIAO nRF52840" (not mbed-enabled). The
  Bluefruit library ships with that board package, nothing extra to install.
*/

#include <Adafruit_TinyUSB.h>   // this board package needs it for Serial over USB
#include <bluefruit.h>

const char *BAND_NAME = "HapticBand";      // the page looks for this name
const int NUM_DOTS = 6;
const int DOT_PINS[NUM_DOTS] = {D0, D1, D3, D4, D5, D8};   // dots 1-6 = cells 11 12 13 21 22 23
const int STATUS_PIN = D9;                 // status motor
const unsigned long FAULT_TIMEOUT_MS = 30000;  // page sends H every 10 s
const unsigned long PATTERN_GAP_MS = 300;  // pause between two queued patterns, so they feel separate
const int MAX_STEPS = 16;
const int QUEUE_SIZE = 4;
const int LINE_MAX = 200;

#ifdef OUTPUT_H0H1
const uint32_t MOTOR_OUT_MODE = OUTPUT_H0H1;   // high drive, as in the troubleshoot sketch
#else
const uint32_t MOTOR_OUT_MODE = OUTPUT;
#endif

// ---------------- Grid patterns: a small queue and a player that never blocks ----------------

struct Step {
  uint8_t dots;      // bit i = dot i+1
  uint16_t onMs;
  uint16_t offMs;
};

struct Pattern {
  Step steps[MAX_STEPS];
  uint8_t count;
};

Pattern patternQueue[QUEUE_SIZE];
uint8_t queueHead = 0, queueLength = 0;

Pattern playing;
bool isPlaying = false;
uint8_t stepIndex = 0;
uint8_t phase = 0;                 // 0 = motors on, 1 = all off, 2 = pause before the next pattern
unsigned long phaseStarted = 0;

void writeDots(uint8_t dots) {
  for (int i = 0; i < NUM_DOTS; i++) digitalWrite(DOT_PINS[i], (dots >> i) & 1 ? HIGH : LOW);
}

bool enqueue(const Pattern &p) {
  if (queueLength == QUEUE_SIZE) return false;
  patternQueue[(queueHead + queueLength) % QUEUE_SIZE] = p;
  queueLength++;
  return true;
}

void startPhase(uint8_t newPhase) {
  phase = newPhase;
  phaseStarted = millis();
  writeDots(phase == 0 ? playing.steps[stepIndex].dots : 0);
}

// Called every loop(): switches the motors when the current phase's time is up.
void updatePlayer() {
  if (!isPlaying) {
    if (queueLength == 0) return;
    playing = patternQueue[queueHead];
    queueHead = (queueHead + 1) % QUEUE_SIZE;
    queueLength--;
    isPlaying = true;
    stepIndex = 0;
    startPhase(0);
    return;
  }
  unsigned long elapsed = millis() - phaseStarted;
  if (phase == 0 && elapsed >= playing.steps[stepIndex].onMs) {
    startPhase(1);
  } else if (phase == 1 && elapsed >= playing.steps[stepIndex].offMs) {
    stepIndex++;
    if (stepIndex < playing.count) startPhase(0);
    else startPhase(2);
  } else if (phase == 2 && elapsed >= PATTERN_GAP_MS) {
    isPlaying = false;           // the next queued pattern starts on the next call
  }
}

// "010000" -> bits; returns false unless exactly NUM_DOTS characters of 0 and 1.
bool parseDots(const char *s, uint8_t &dots) {
  dots = 0;
  for (int i = 0; i < NUM_DOTS; i++) {
    if (s[i] == '1') dots |= (1 << i);
    else if (s[i] != '0') return false;
  }
  return true;
}

// "010000:200,150;010000:200,0" -> Pattern. Returns an error message, or nullptr if it parsed.
const char *parsePattern(const char *s, Pattern &p) {
  p.count = 0;
  while (*s) {
    if (p.count == MAX_STEPS) return "too many steps";
    Step &step = p.steps[p.count];
    if (!parseDots(s, step.dots)) return "dots must be 6 characters of 0 and 1";
    s += NUM_DOTS;
    if (*s++ != ':') return "expected : after the dots";
    char *end;
    long on = strtol(s, &end, 10);
    if (end == s || on <= 0 || on > 5000) return "on must be 1 to 5000 ms";
    s = end;
    long off = 0;
    if (*s == ',') {
      s++;
      off = strtol(s, &end, 10);
      if (end == s || off < 0 || off > 5000) return "off must be 0 to 5000 ms";
      s = end;
    }
    step.onMs = on;
    step.offMs = off;
    p.count++;
    if (*s == ';') s++;
    else if (*s) return "expected ; between steps";
  }
  return p.count ? nullptr : "empty pattern";
}

// ---------------- Status motor: simple on/off pattern player ----------------

const uint16_t PATTERN_TEST[] = {600, 0};
const uint16_t PATTERN_FAULT[] = {150, 150, 150, 150, 150, 0};
const uint16_t PATTERN_CONNECTED[] = {120, 0};

struct Motor {
  int pin;
  const uint16_t *pattern;
  uint8_t step;
  unsigned long stepStarted;

  Motor(int p) : pin(p), pattern(nullptr), step(0), stepStarted(0) {}

  void play(const uint16_t *p) {   // a new pattern replaces one that is still playing
    pattern = p;
    step = 0;
    stepStarted = millis();
    digitalWrite(pin, HIGH);       // even steps are "on", odd steps are "off"
  }
  void update() {
    if (!pattern) return;
    if (millis() - stepStarted < pattern[step]) return;
    step++;
    stepStarted = millis();
    if (pattern[step] == 0) {      // end of the pattern
      pattern = nullptr;
      digitalWrite(pin, LOW);
      return;
    }
    digitalWrite(pin, step % 2 == 0 ? HIGH : LOW);
  }
};

Motor statusMotor(STATUS_PIN);

// ---------------- Connection, faults, commands ----------------

BLEUart bleuart;
char cellState[NUM_DOTS + 1] = "000000";
bool heartbeatSeen = false;        // fault timeout only runs once the page sends heartbeats
bool faulted = false;
bool goodbye = false;              // page said X before disconnecting
unsigned long lastMessage = 0;
volatile bool justConnected = false;
volatile bool justDisconnected = false;

void setRgb(bool r, bool g, bool b) {   // LOW turns the onboard LED colours on
  digitalWrite(LED_RED, r ? LOW : HIGH);
  digitalWrite(LED_GREEN, g ? LOW : HIGH);
  digitalWrite(LED_BLUE, b ? LOW : HIGH);
}

void reply(const char *text) {
  Serial.println(text);
  if (Bluefruit.connected()) bleuart.println(text);
}

void fault(const char *why) {
  if (faulted) return;
  faulted = true;
  statusMotor.play(PATTERN_FAULT);
  Serial.print("FAULT: ");
  Serial.println(why);
}

void testAllDots() {
  Pattern p;
  p.count = NUM_DOTS;
  for (int i = 0; i < NUM_DOTS; i++) p.steps[i] = {(uint8_t)(1 << i), 250, 150};
  reply(enqueue(p) ? "ok T" : "err queue full");
}

void handleLine(const char *line) {
  lastMessage = millis();
  if (line[0] != '?') faulted = false;   // any message clears a fault
  switch (line[0]) {
    case 'P': {
      Pattern p;
      const char *error = parsePattern(line + 1, p);
      if (error) {
        Serial.print("Bad pattern: "); Serial.println(line);
        if (Bluefruit.connected()) { bleuart.print("err "); bleuart.println(error); }
        Serial.print("err "); Serial.println(error);
      } else {
        reply(enqueue(p) ? "ok P" : "err queue full");
      }
      break;
    }
    case 'M': {
      uint8_t dots;
      if (strlen(line) == NUM_DOTS + 1 && parseDots(line + 1, dots)) {
        memcpy(cellState, line + 1, NUM_DOTS);
        reply("ok M");
      } else {
        reply("err M needs 6 characters of 0 and 1");
      }
      break;
    }
    case 'T': testAllDots(); break;
    case 'S': statusMotor.play(PATTERN_TEST); reply("ok S"); break;
    case 'H': heartbeatSeen = true; reply("ok H"); break;
    case 'X': goodbye = true; heartbeatSeen = false; reply("ok X"); break;
    case '?':
      Serial.print("connected="); Serial.print(Bluefruit.connected());
      Serial.print(" cells="); Serial.print(cellState);
      Serial.print(" queued="); Serial.print(queueLength);
      Serial.print(" heartbeat="); Serial.print(heartbeatSeen);
      Serial.print(" faulted="); Serial.println(faulted);
      if (Bluefruit.connected()) { bleuart.print("state "); bleuart.println(cellState); }
      break;
    default:
      Serial.print("Unknown command: "); Serial.println(line);
      if (Bluefruit.connected()) bleuart.println("err unknown command");
  }
}

// Bytes arrive in pieces (Bluetooth sends at most 20 at a time); a newline ends a command.
struct LineReader {
  char buffer[LINE_MAX + 1];
  int length = 0;
  bool overflow = false;

  void feed(char c) {
    if (c == '\n' || c == '\r') {
      if (overflow) reply("err line too long");
      else if (length > 0) { buffer[length] = 0; handleLine(buffer); }
      length = 0;
      overflow = false;
    } else if (length < LINE_MAX) {
      buffer[length++] = c;
    } else {
      overflow = true;
    }
  }
};

LineReader fromBluetooth, fromSerial;

// Bluetooth callbacks run outside loop(), so they only set flags; loop() does the work.
void onConnect(uint16_t conn_handle) { justConnected = true; }
void onDisconnect(uint16_t conn_handle, uint8_t reason) { justDisconnected = true; }

void startAdvertising() {
  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addTxPower();
  Bluefruit.Advertising.addService(bleuart);   // the page filters on this service
  Bluefruit.ScanResponse.addName();            // and on the name
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.setInterval(32, 244);  // fast at first, then slower to save battery
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.start(0);              // advertise until someone connects
}

void setup() {
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_BLUE, OUTPUT);
  setRgb(0, 0, 0);
  for (int i = 0; i < NUM_DOTS; i++) pinMode(DOT_PINS[i], MOTOR_OUT_MODE);
  writeDots(0);
  pinMode(STATUS_PIN, MOTOR_OUT_MODE);
  digitalWrite(STATUS_PIN, LOW);

  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 2000) delay(10);   // do not wait forever on battery

  Bluefruit.begin();
  Bluefruit.setTxPower(4);
  Bluefruit.setName(BAND_NAME);
  Bluefruit.Periph.setConnectCallback(onConnect);
  Bluefruit.Periph.setDisconnectCallback(onDisconnect);
  bleuart.begin();
  startAdvertising();

  Serial.println();
  Serial.println("=== Wristband cue receiver (2 x 3 grid) ===");
  Serial.print("Advertising as "); Serial.println(BAND_NAME);
  Serial.println("Set the Serial Monitor line ending to Newline. Try: T, or P010000:200,150;010000:200,0");
}

void loop() {
  if (justConnected) {
    justConnected = false;
    goodbye = false;
    faulted = false;
    lastMessage = millis();
    statusMotor.play(PATTERN_CONNECTED);
    Serial.println("Page connected");
  }
  if (justDisconnected) {
    justDisconnected = false;
    Serial.println("Page disconnected");
    if (!goodbye) fault("lost the page");
    heartbeatSeen = false;
    memcpy(cellState, "000000", NUM_DOTS);
  }

  while (bleuart.available()) fromBluetooth.feed((char)bleuart.read());
  while (Serial.available()) fromSerial.feed((char)Serial.read());

  if (Bluefruit.connected() && heartbeatSeen && millis() - lastMessage > FAULT_TIMEOUT_MS) {
    fault("no message from the page");
  }

  updatePlayer();
  statusMotor.update();

  if (faulted) setRgb(1, 0, 0);
  else if (Bluefruit.connected()) setRgb(0, 1, 0);
  else setRgb(0, 0, (millis() / 500) % 2);   // blink blue while waiting
}
