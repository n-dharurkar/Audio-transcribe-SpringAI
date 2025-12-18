package com.audio.transcribe;

import org.springframework.ai.audio.transcription.AudioTranscriptionPrompt;
import org.springframework.ai.audio.transcription.AudioTranscriptionResponse;
import org.springframework.ai.openai.OpenAiAudioTranscriptionModel;
import org.springframework.ai.openai.OpenAiAudioTranscriptionOptions;
import org.springframework.ai.openai.api.OpenAiAudioApi;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.FileSystemResource;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.io.IOException;

@RestController
@RequestMapping("/api/transcribe")
public class TranscriptionController {

    // Spring AI will automatically configure and inject this bean
    private final OpenAiAudioTranscriptionModel transcriptionModel;

    // Modern approach: Spring handles the API Key and creation behind the scenes
//    public TranscriptionController(OpenAiAudioTranscriptionModel transcriptionModel) {
//        this.transcriptionModel = transcriptionModel;
//    }

    public TranscriptionController(@Value("${spring.ai.openai.api-key}") String apiKey) {
        OpenAiAudioApi openAiAudioApi = OpenAiAudioApi.builder()
                .apiKey(apiKey)
                .build();
        this.transcriptionModel = new OpenAiAudioTranscriptionModel(openAiAudioApi);
    }

    @PostMapping
    public ResponseEntity<String> transcribeAudio(@RequestParam("file") MultipartFile file) throws IOException {
        // Create a temp file
        File tempFile = File.createTempFile("audio", ".wav");
        file.transferTo(tempFile);

        try {
            // 1. Fix: Use .model() instead of .withModel()
            // 2. Fix: Ensure Whisper-1 is used (standard for transcription)
            OpenAiAudioTranscriptionOptions transcriptionOptions =
                    OpenAiAudioTranscriptionOptions.builder()
                            .model("whisper-1") // Changed from .withModel()
                            .responseFormat(OpenAiAudioApi.TranscriptResponseFormat.TEXT) // Changed from .withResponseFormat()
                            .language("en") // Changed from .withLanguage()
                            .temperature(0.2f) // Changed from .withTemperature()
                            .build();

            FileSystemResource audioFile = new FileSystemResource(tempFile);

            // 3. Fix: Use 'transcriptionOptions' instead of 'options'
            AudioTranscriptionPrompt transcriptionRequest = new AudioTranscriptionPrompt(audioFile, transcriptionOptions);
            AudioTranscriptionResponse response = transcriptionModel.call(transcriptionRequest);

            return new ResponseEntity<>(response.getResult().getOutput(), HttpStatus.OK);
        } finally {
            // Always clean up files in a finally block
            if (tempFile.exists()) {
                tempFile.delete();
            }
        }
    }
}