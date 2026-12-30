// Voice-controlled LED + DHT11 on ESP32-C3 (Edge Impulse keyword spotting)
// Words: on, off, temperature, humidity   (noise / unknown are ignored)

// Run the model on a new 250 ms slice of audio, over a sliding 1 s window
#define EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW 4

// Edge Impulse library header (check lib/<library>/src/ if the build can't find it)
#include <voice_recognition_esp32c3_inferencing.h>

#include <Arduino.h>
#include <ESP_I2S.h>
#include <DHT.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>

// ---------------- Pins ----------------
#define I2S_SCK   4
#define I2S_WS    5
#define I2S_SD    6
#define LED_PIN   3
#define DHT_PIN   7
#define DHT_TYPE  DHT11
#define OLED_SDA  1
#define OLED_SCL  0
#define OLED_ADDR 0x3C                  // SH1106 modules are usually 0x3C (some 0x3D)

// ---------------- Settings ----------------
const int      SHIFT          = 11;     // MUST match the SHIFT used when recording training data
const float    CONFIDENCE     = 0.60f;  // minimum score to accept a command (raise if it false-triggers)
const int      REQUIRED_HITS  = 1;      // consecutive confident slices needed (scores are already smoothed)
const uint32_t COOLDOWN_MS    = 1500;   // ignore new commands for this long after one fires
#define PRINT_PREDICTIONS 1             // 1 = print every confident-ish prediction (useful for testing)

// ---------------- Push-to-talk ----------------
// 1 = press the button, then say the command (no false triggers from normal talk)
// 0 = always listening (original behaviour)
#define PUSH_TO_TALK   1
#define BUTTON_PIN     9                // BOOT button on most ESP32-C3 boards (or wire a button from a GPIO to GND)
const uint32_t LISTEN_MS    = 2000;     // how long to listen after the button press
const float    PTT_MIN_CONF = 0.40f;    // a command must reach at least this score during the window

I2SClass mic;
DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_SH1106G display(128, 64, &Wire, -1);
bool oledOk = false;
bool ledOn  = false;

// Draws the screen:  top bar (title + LED state), big main text, small bottom line
static void showScreen(const char* big, const char* small) {
    if (!oledOk) return;
    display.clearDisplay();
    display.setTextColor(SH110X_WHITE);

    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("Voice Control");
    display.setCursor(86, 0);
    display.print(ledOn ? "LED:ON" : "LED:OFF");
    display.drawLine(0, 10, 127, 10, SH110X_WHITE);

    display.setTextSize(2);
    display.setCursor(0, 24);
    display.print(big);

    display.setTextSize(1);
    display.setCursor(0, 54);
    display.print(small);

    display.display();
}

// ---------------- Audio double buffer ----------------
static int16_t* buffers[2];
static volatile uint8_t bufSelect = 0;   // buffer currently being filled
static volatile bool    bufReady  = false;
static volatile bool    overrun   = false;
static uint32_t         bufCount  = 0;

// Reads the mic continuously and fills 250 ms slices.
// Uses the SAME conversion (shift + DC filter) as the recording firmware,
// so the model hears audio exactly like its training data.
static void captureTask(void* arg) {
    const int N = 256;
    static int32_t raw[N];
    float prevX = 0, prevY = 0;

    while (true) {
        size_t bytes = mic.readBytes((char*)raw, sizeof(raw));
        int n = bytes / sizeof(int32_t);

        for (int i = 0; i < n; i++) {
            float x = (float)(raw[i] >> SHIFT);
            float y = x - prevX + 0.995f * prevY;   // remove DC offset
            prevX = x;
            prevY = y;
            if (y > 32767)  y = 32767;
            if (y < -32768) y = -32768;

            buffers[bufSelect][bufCount++] = (int16_t)y;

            if (bufCount >= EI_CLASSIFIER_SLICE_SIZE) {
                if (bufReady) overrun = true;       // previous slice not processed in time
                bufSelect ^= 1;
                bufCount = 0;
                bufReady = true;
            }
        }
    }
}

// Edge Impulse asks for audio through this callback
static int getAudio(size_t offset, size_t length, float* out) {
    numpy::int16_to_float(&buffers[bufSelect ^ 1][offset], out, length);
    return 0;
}

static bool isCommand(const char* label) {
    return !strcasecmp(label, "on") || !strcasecmp(label, "off") ||
           !strcasecmp(label, "temperature") || !strcasecmp(label, "humidity");
}

static void doAction(const char* label, float conf) {
    Serial.printf("\n>> Heard '%s' (%.0f%%)\n", label, conf * 100);

    char big[24];
    char small[32];
    snprintf(small, sizeof(small), "Heard %s %.0f%%", label, conf * 100);   // fits 21 chars

    if (!strcasecmp(label, "on")) {
        ledOn = true;
        digitalWrite(LED_PIN, HIGH);
        Serial.println("   LED ON");
        snprintf(big, sizeof(big), "LED ON");
    }
    else if (!strcasecmp(label, "off")) {
        ledOn = false;
        digitalWrite(LED_PIN, LOW);
        Serial.println("   LED OFF");
        snprintf(big, sizeof(big), "LED OFF");
    }
    else if (!strcasecmp(label, "temperature")) {
        float t = dht.readTemperature();
        if (isnan(t)) {
            Serial.println("   DHT11 read failed - check wiring");
            snprintf(big, sizeof(big), "DHT error");
        } else {
            Serial.printf("   Temperature: %.1f C\n", t);
            snprintf(big, sizeof(big), "%.1f C", t);
        }
    }
    else if (!strcasecmp(label, "humidity")) {
        float h = dht.readHumidity();
        if (isnan(h)) {
            Serial.println("   DHT11 read failed - check wiring");
            snprintf(big, sizeof(big), "DHT error");
        } else {
            Serial.printf("   Humidity: %.1f %%\n", h);
            snprintf(big, sizeof(big), "%.1f %%RH", h);
        }
    }
    else {
        return;
    }

    showScreen(big, small);
}

void setup() {
    Serial.begin(115200);
    delay(2000);

    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);
    pinMode(BUTTON_PIN, INPUT_PULLUP);
    dht.begin();

    Wire.begin(OLED_SDA, OLED_SCL);
    delay(250);                                   // give the OLED time to power up
    oledOk = display.begin(OLED_ADDR, true);
    if (!oledOk) Serial.println("OLED not found - check wiring/address (continuing without it)");
    showScreen("Starting", "Loading model...");

    buffers[0] = (int16_t*)malloc(EI_CLASSIFIER_SLICE_SIZE * sizeof(int16_t));
    buffers[1] = (int16_t*)malloc(EI_CLASSIFIER_SLICE_SIZE * sizeof(int16_t));
    if (!buffers[0] || !buffers[1]) {
        Serial.println("ERROR: could not allocate audio buffers");
        while (true) delay(1000);
    }

    mic.setPins(I2S_SCK, I2S_WS, -1, I2S_SD);
    if (!mic.begin(I2S_MODE_STD, EI_CLASSIFIER_FREQUENCY, I2S_DATA_BIT_WIDTH_32BIT,
                   I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
        Serial.println("ERROR: I2S init failed");
        while (true) delay(1000);
    }

    run_classifier_init();

    Serial.println("Labels in model:");
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf("  %s\n", ei_classifier_inferencing_categories[i]);
    }

    xTaskCreate(captureTask, "mic", 4096, NULL, 5, NULL);
#if PUSH_TO_TALK
    Serial.println("\nReady. Press the button, then say ON, OFF, TEMPERATURE or HUMIDITY");
    showScreen("Ready", "Press btn + speak");
#else
    Serial.println("\nListening... say ON, OFF, TEMPERATURE or HUMIDITY");
    showScreen("Listening", "Say a command...");
#endif
}

#if PUSH_TO_TALK
static bool     listening   = false;
static uint32_t listenStart = 0;
static float    peak[EI_CLASSIFIER_LABEL_COUNT];

// Called on every slice: tracks each command's best score during the window,
// then picks the strongest command when the window ends.
static void pushToTalkStep(ei_impulse_result_t& result) {
    if (!listening) return;

    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (result.classification[i].value > peak[i]) peak[i] = result.classification[i].value;
    }

    if (millis() - listenStart < LISTEN_MS) return;
    listening = false;

    int bestCmd = -1;
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (!isCommand(result.classification[i].label)) continue;
        if (bestCmd < 0 || peak[i] > peak[bestCmd]) bestCmd = (int)i;
    }

    Serial.print("  peaks:");
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf(" %s=%.2f", result.classification[i].label, peak[i]);
    }
    Serial.println();

    if (bestCmd >= 0 && peak[bestCmd] >= PTT_MIN_CONF) {
        doAction(result.classification[bestCmd].label, peak[bestCmd]);
    } else {
        Serial.println(">> Didn't catch that");
        showScreen("Try again", "Press btn + speak");
    }
}
#endif

void loop() {
#if PUSH_TO_TALK
    static bool lastBtn = HIGH;
    bool btn = digitalRead(BUTTON_PIN);
    if (lastBtn == HIGH && btn == LOW && !listening) {      // button just pressed
        listening = true;
        listenStart = millis();
        for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) peak[i] = 0;
        Serial.println("\n[listening...]");
        showScreen("Speak now", "Listening...");
    }
    lastBtn = btn;
#endif

    if (!bufReady) {
        delay(1);
        return;
    }
    bufReady = false;

    if (overrun) {
        Serial.println("(warning: audio slice dropped)");
        overrun = false;
    }

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_SLICE_SIZE;
    signal.get_data = &getAudio;

    ei_impulse_result_t result = { 0 };
    EI_IMPULSE_ERROR err = run_classifier_continuous(&signal, &result, false);
    if (err != EI_IMPULSE_OK) {
        Serial.printf("ERROR: classifier failed (%d)\n", err);
        return;
    }

    // Find the most likely label
    size_t best = 0;
    for (size_t i = 1; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (result.classification[i].value > result.classification[best].value) best = i;
    }
    const char* label = result.classification[best].label;
    float conf = result.classification[best].value;

#if PUSH_TO_TALK
    pushToTalkStep(result);
    return;                                  // always-listening logic below is skipped
#endif

#if PRINT_PREDICTIONS
    if (isCommand(label) && conf >= 0.5f) {
        Serial.printf("  [%s %.2f]\n", label, conf);
    }
#endif

    // Act only after REQUIRED_HITS confident predictions of the same command in a row
    static const char* lastLabel = nullptr;
    static int hits = 0;
    static uint32_t lastAction = 0;

    if (isCommand(label) && conf >= CONFIDENCE) {
        if (lastLabel && !strcmp(lastLabel, label)) hits++;
        else { lastLabel = label; hits = 1; }
    } else {
        lastLabel = nullptr;
        hits = 0;
    }

    if (hits >= REQUIRED_HITS && millis() - lastAction > COOLDOWN_MS) {
        doAction(label, conf);
        lastAction = millis();
        hits = 0;
        lastLabel = nullptr;
    }
}