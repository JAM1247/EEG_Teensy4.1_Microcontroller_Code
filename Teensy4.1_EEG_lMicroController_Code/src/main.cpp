
// Last worked on by Jamshaid Ali (11/24/25)

#include <Arduino.h>

// Pin Setup 
const int analogPins[] = {A0, A1, A2, A3, A4, A5, A6, A7, A8, A9};
const int csPins[]     = {12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2};

const int numAnalog = sizeof(analogPins) / sizeof(analogPins[0]);  // 10
const int numCs     = sizeof(csPins)     / sizeof(csPins[0]);      // 11

const int sckPin    = 13;
#define SERIAL_PI Serial8  // Teensy Serial8: TX pin 3

// Constants
bool RaspOutEn = false;   
bool CSVEn     = true;    



// Switched to 250 Hz
const unsigned long sampleIntervalMs = 4;
unsigned long lastSampleTime = 0;

void handleCommands();

void setup() {
  // Set ADC to 12-bit resolution (0–4095)
  analogReadResolution(12);

  // Initialize chip select pins as outputs and pull LOW
  for (int i = 0; i < numCs; i++) {
    pinMode(csPins[i], OUTPUT);
    digitalWrite(csPins[i], LOW);  // active-low (or just kept low if unused)
  }

  // Set SCK pin as output and LOW initially
  pinMode(sckPin, OUTPUT);
  digitalWrite(sckPin, LOW);

  // USB Serial for laptop
  Serial.begin(115200);

  // Serial8 for Raspberry Pi
  SERIAL_PI.begin(115200);

  // CSV header
  if (CSVEn) {
    Serial.println("Teensy 4.1 Ready: 250Hz Sampling, 12-bit ADC");
    Serial.print("Timestamp(ms)");
    for (int i = 0; i < numAnalog; i++) {
      Serial.print(",A");
      Serial.print(i);
    }
    Serial.println();
  }
}


void loop() {
  // Checks for control commands from laptop
  handleCommands();

  unsigned long now = millis();

  if (now - lastSampleTime >= sampleIntervalMs) {
    lastSampleTime = now;

    int analogValues[numAnalog];

    // Reads all analog channels (0..9)
    for (int i = 0; i < numAnalog; i++) {
      analogValues[i] = analogRead(analogPins[i]);
    }

    // Pulse SCK as a sync/clock signal
    digitalWrite(sckPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(sckPin, LOW);

    // Send data to Raspberry Pi if enabled
    if (RaspOutEn) {
      SERIAL_PI.print(now);
      for (int i = 0; i < numAnalog; i++) {
        SERIAL_PI.print(",");
        SERIAL_PI.print(analogValues[i]);
      }
      SERIAL_PI.println();
    }

    // Send CSV data to laptop over USB serial if enabled
    if (CSVEn) {
      Serial.print(now);
      for (int i = 0; i < numAnalog; i++) {
        Serial.print(",");
        Serial.print(analogValues[i]);
      }
      Serial.println();
    }
  }
}






// Handle simple text commands from laptop
void handleCommands() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd.equalsIgnoreCase("pi_on")) {
      RaspOutEn = true;
      Serial.println("Pi output: ON");
    } else if (cmd.equalsIgnoreCase("pi_off")) {
      RaspOutEn = false;
      Serial.println("Pi output: OFF");
    } else if (cmd.equalsIgnoreCase("csv_on")) {
      CSVEn = true;
      Serial.println("CSV output: ON");
    } else if (cmd.equalsIgnoreCase("csv_off")) {
      CSVEn = false;
      Serial.println("CSV output: OFF");
    } else {
      Serial.println("Unknown cmd. Use: pi_on, pi_off, csv_on, csv_off");
    }
  }
}




