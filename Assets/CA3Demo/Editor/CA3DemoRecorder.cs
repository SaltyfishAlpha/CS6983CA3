using System.IO;
using UnityEditor;
using UnityEditor.Recorder;
using UnityEditor.Recorder.Encoder;
using UnityEditor.Recorder.Input;
using UnityEngine;

/// <summary>
/// Menu "CA3 Demo/Record live tracking": enters Play mode, adds CA3DemoDirector, records the Game view
/// to MP4 (1920x1080, 30 fps, constant frame rate) with Unity Recorder, then exits Play mode.
/// Output: D:\toolkits\claude\intuitive-motion-portfolio\videos\ca3-live-tracking.mp4
/// </summary>
[InitializeOnLoad]
public static class CA3DemoRecorder
{
    const string PendingKey = "CA3Demo.pending";
    const string OutputDir = @"D:\toolkits\claude\intuitive-motion-portfolio\videos";
    const string OutputName = "ca3-live-tracking";

    static RecorderController controller;
    static CA3DemoDirector director;

    static CA3DemoRecorder()
    {
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
    }

    [MenuItem("CA3 Demo/Record live tracking")]
    static void Record()
    {
        if (EditorApplication.isPlaying)
        {
            Debug.LogWarning("CA3 Demo: stop Play mode first.");
            return;
        }
        SessionState.SetBool(PendingKey, true);
        EditorApplication.EnterPlaymode();
    }

    [MenuItem("CA3 Demo/Preview without recording")]
    static void Preview()
    {
        if (EditorApplication.isPlaying) return;
        SessionState.SetBool(PendingKey + ".preview", true);
        EditorApplication.EnterPlaymode();
    }

    static void OnPlayModeChanged(PlayModeStateChange change)
    {
        if (change == PlayModeStateChange.EnteredPlayMode)
        {
            bool record = SessionState.GetBool(PendingKey, false);
            bool preview = SessionState.GetBool(PendingKey + ".preview", false);
            SessionState.SetBool(PendingKey, false);
            SessionState.SetBool(PendingKey + ".preview", false);
            if (!record && !preview) return;

            director = new GameObject("CA3DemoDirector").AddComponent<CA3DemoDirector>();
            if (record) EditorApplication.update += Tick;
            else EditorApplication.update += PreviewTick;
        }
        else if (change == PlayModeStateChange.ExitingPlayMode)
        {
            StopIfRecording();
            EditorApplication.update -= Tick;
            EditorApplication.update -= PreviewTick;
        }
    }

    static void PreviewTick()
    {
        if (director == null || !director.Finished) return;
        EditorApplication.update -= PreviewTick;
        EditorApplication.ExitPlaymode();
    }

    static void Tick()
    {
        if (director == null) { EditorApplication.update -= Tick; return; }

        if (controller == null && director.ReadyToRecord && !director.Finished)
            StartRecording();

        if (director.Finished)
        {
            EditorApplication.update -= Tick;
            StopIfRecording();
            EditorApplication.ExitPlaymode();
        }
    }

    static void StartRecording()
    {
        Directory.CreateDirectory(OutputDir);

        var settings = ScriptableObject.CreateInstance<RecorderControllerSettings>();
        var movie = ScriptableObject.CreateInstance<MovieRecorderSettings>();
        movie.name = "CA3 live tracking";
        movie.Enabled = true;
        movie.EncoderSettings = new CoreEncoderSettings
        {
            Codec = CoreEncoderSettings.OutputCodec.MP4,
            EncodingQuality = CoreEncoderSettings.VideoEncodingQuality.High,
        };
        movie.ImageInputSettings = new GameViewInputSettings { OutputWidth = 1920, OutputHeight = 1080 };
        movie.CaptureAudio = false;
        movie.OutputFile = Path.Combine(OutputDir, OutputName);   // Recorder adds .mp4

        settings.AddRecorderSettings(movie);
        settings.SetRecordModeToManual();
        settings.FrameRatePlayback = FrameRatePlayback.Constant;
        settings.FrameRate = 30f;
        settings.CapFrameRate = true;

        controller = new RecorderController(settings);
        controller.PrepareRecording();
        controller.StartRecording();
        Debug.Log($"CA3 Demo: recording to {movie.OutputFile}.mp4");
    }

    static void StopIfRecording()
    {
        if (controller == null) return;
        if (controller.IsRecording()) controller.StopRecording();
        controller = null;
        Debug.Log($"CA3 Demo: saved {Path.Combine(OutputDir, OutputName)}.mp4");
    }
}
