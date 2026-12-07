import AVFoundation
import Foundation

// Usage: render_dls_midi <input.mid> <output.wav> <duration_sec>
guard CommandLine.arguments.count >= 4,
      let durationSec = Double(CommandLine.arguments[3]) else {
    fputs("Usage: render_dls_midi <input.mid> <output.wav> <duration_sec>\n", stderr)
    exit(1)
}

let midiURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outURL = URL(fileURLWithPath: CommandLine.arguments[2])
let soundBankURL = URL(fileURLWithPath: "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls")

let engine = AVAudioEngine()
let sampleRate: Double = 44100.0
let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!

// Map Yamaha Style channels 11..16 (0-indexed 10..15) to realistic GM programs in gs_instruments.dls
let channelPrograms: [UInt8: UInt8] = [
    10: 33, // Ch 11 Bass -> Fingered Electric Bass
    11: 27, // Ch 12 Chd1 -> Clean Electric Guitar
    12: 0,  // Ch 13 Chd2 -> Acoustic Grand Piano
    13: 48, // Ch 14 Pad  -> String Ensemble 1
    14: 81, // Ch 15 Phr1 -> Lead 2 (Sawtooth)
    15: 80, // Ch 16 Phr2 -> Lead 1 (Square)
]

var samplers: [UInt8: AVAudioUnitSampler] = [:]
for (ch, prog) in channelPrograms {
    let sampler = AVAudioUnitSampler()
    engine.attach(sampler)
    engine.connect(sampler, to: engine.mainMixerNode, format: format)
    do {
        try sampler.loadSoundBankInstrument(
            at: soundBankURL,
            program: prog,
            bankMSB: UInt8(kAUSampler_DefaultMelodicBankMSB),
            bankLSB: UInt8(kAUSampler_DefaultBankLSB)
        )
    } catch {
        // Fallback silently if bank load fails
    }
    samplers[ch] = sampler
}

do {
    try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 4096)
    try engine.start()

    let sequencer = AVAudioSequencer(audioEngine: engine)
    try sequencer.load(from: midiURL, options: [])
    for track in sequencer.tracks {
        // Route each track to its matching channel sampler if possible
        if let firstName = track.destinationAudioUnit as? AVAudioUnitSampler {
            _ = firstName
        }
    }
    // In AVAudioSequencer, sequencer.tracks contains only the melodic MIDI tracks (tempoTrack is separate)
    let trackChannelMap: [Int: UInt8] = [0: 10, 1: 11, 2: 12, 3: 13, 4: 14, 5: 15]
    for (idx, track) in sequencer.tracks.enumerated() {
        if let ch = trackChannelMap[idx], let sampler = samplers[ch] {
            track.destinationAudioUnit = sampler
        } else {
            track.isMuted = true
        }
    }

    sequencer.prepareToPlay()
    try sequencer.start()

    let outFile = try AVAudioFile(forWriting: outURL, settings: [
        AVFormatIDKey: kAudioFormatLinearPCM,
        AVSampleRateKey: sampleRate,
        AVNumberOfChannelsKey: 2,
        AVLinearPCMBitDepthKey: 16,
        AVLinearPCMIsFloatKey: false,
    ])

    let totalFrames = AVAudioFramePosition(ceil(durationSec * sampleRate))
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4096)!
    var rendered: AVAudioFramePosition = 0

    while rendered < totalFrames {
        let framesToRender = AVAudioFrameCount(min(4096, totalFrames - rendered))
        let status = try engine.renderOffline(framesToRender, to: buffer)
        if status == .success {
            try outFile.write(from: buffer)
            rendered += AVAudioFramePosition(buffer.frameLength)
        } else {
            break
        }
    }
    sequencer.stop()
    engine.stop()
} catch {
    fputs("Render error: \(error)\n", stderr)
    exit(1)
}
