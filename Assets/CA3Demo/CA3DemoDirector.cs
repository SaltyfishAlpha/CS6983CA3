using UnityEngine;

/// <summary>
/// Scripted demo for the portfolio video. Added at runtime by the editor menu "CA3 Demo/Record live tracking".
/// Puts the scene into live-tracking mode (same switches as SCENE_MODES.txt), then moves the IK target
/// along a fixed path: settle, slow circle, step jumps, out of reach, back home.
/// Everything it changes happens in Play mode, so the scene asset is not modified.
/// </summary>
[DefaultExecutionOrder(-100)]
public class CA3DemoDirector : MonoBehaviour
{
    public bool showCaptions = true;

    public bool ReadyToRecord { get; private set; }
    public bool Finished { get; private set; }

    ArmAgent agent;
    ArmJointController joints;
    IkGoalProvider ik;
    WorldModelController policy;
    WorldModelDriver driver;
    RolloutRecorder recorder;
    Transform target;
    Camera cam;

    Vector3 home;        // end-effector position after settling
    Vector3 basePos;     // arm base (joint 1)
    Vector3 right, up, outward;
    float t0 = -1f;
    string caption = "";

    // timeline (seconds after recording starts)
    const float Settle = 3f, CircleEnd = 15f, StepsEnd = 25f, ReachEnd = 33f, End = 38f;

    void Awake()
    {
        agent = FindAnyObjectByType<ArmAgent>(FindObjectsInactive.Include);
        joints = FindAnyObjectByType<ArmJointController>(FindObjectsInactive.Include);
        ik = FindAnyObjectByType<IkGoalProvider>(FindObjectsInactive.Include);
        policy = FindAnyObjectByType<WorldModelController>(FindObjectsInactive.Include);
        driver = FindAnyObjectByType<WorldModelDriver>(FindObjectsInactive.Include);
        recorder = FindAnyObjectByType<RolloutRecorder>(FindObjectsInactive.Include);
        cam = Camera.main;

        if (agent == null || joints == null || ik == null || ik.target == null)
        {
            Debug.LogError("CA3DemoDirector: need ArmAgent, ArmJointController and IkGoalProvider with a target.");
            Finished = true;
            enabled = false;
            return;
        }
        target = ik.target;

        // Live-tracking mode (SCENE_MODES.txt)
        if (recorder != null) recorder.enabled = false;
        joints.randomGoals = false;
        joints.emitActions = false;
        ik.enabled = true;
        if (policy != null) policy.enabled = true;
        if (driver != null) driver.enabled = true;
    }

    void Start()
    {
        if (Finished) return;
        StartCoroutine(Run());
    }

    System.Collections.IEnumerator Run()
    {
        // Let the arm settle at home before recording.
        for (int i = 0; i < 90; i++) yield return null;

        basePos = agent.joints != null && agent.joints.Length > 0 && agent.joints[0] != null
            ? agent.joints[0].transform.position
            : agent.transform.position;
        home = agent.endEffector != null ? agent.endEffector.position : target.position;
        target.position = home;

        Vector3 camFwd = cam != null ? cam.transform.forward : Vector3.forward;
        right = cam != null ? cam.transform.right : Vector3.right;
        right.y = 0f; right.Normalize();
        up = Vector3.up;
        outward = Vector3.ProjectOnPlane(-camFwd, Vector3.up).normalized;   // toward the camera

        FrameCamera();
        StyleTarget();

        for (int i = 0; i < 15; i++) yield return null;
        ReadyToRecord = true;
        t0 = Time.time;
    }

    public float cameraDistance = 2.3f;
    public float orbitDegrees = 14f;
    public float targetDiameter = 0.07f;
    Vector3 lookAt, camOffset;

    void FrameCamera()
    {
        if (cam == null) return;
        lookAt = basePos + up * 0.55f;
        Vector3 dir = cam.transform.position - lookAt;
        float elev = Mathf.Clamp(Vector3.Angle(Vector3.ProjectOnPlane(dir, Vector3.up), dir), 12f, 30f);
        Vector3 flat = Vector3.ProjectOnPlane(dir, Vector3.up).normalized;
        camOffset = Quaternion.AngleAxis(-elev, Vector3.Cross(Vector3.up, flat)) * flat * cameraDistance;
        PlaceCamera(0f);
    }

    void PlaceCamera(float t)
    {
        if (cam == null) return;
        float yaw = orbitDegrees * Mathf.Sin(2f * Mathf.PI * t / End);
        cam.transform.position = lookAt + Quaternion.AngleAxis(yaw, Vector3.up) * camOffset;
        cam.transform.LookAt(lookAt);
    }

    void StyleTarget()
    {
        target.localScale = Vector3.one * targetDiameter / Mathf.Max(1e-4f,
            target.parent != null ? target.parent.lossyScale.x : 1f);
        var r = target.GetComponent<Renderer>();
        if (r == null) return;
        var m = new Material(r.sharedMaterial);
        var c = new Color(1f, 0.78f, 0.1f);
        m.color = c;
        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", c);
        m.EnableKeyword("_EMISSION");
        if (m.HasProperty("_EmissionColor")) m.SetColor("_EmissionColor", c * 1.5f);
        r.material = m;
    }

    void Update()
    {
        if (t0 < 0f || Finished) return;
        float t = Time.time - t0;
        target.position = TargetAt(t);
        PlaceCamera(t);
        if (t >= End) Finished = true;
    }

    Vector3 TargetAt(float t)
    {
        if (t < Settle)
        {
            caption = "Learned controller + DLS IK: the arm tracks the target sphere";
            return home;
        }
        if (t < CircleEnd)
        {
            caption = "Slow circle: IK turns the 3D target into joint goals every physics step";
            float u = (t - Settle) / (CircleEnd - Settle);          // 0..1, two loops
            float a = u * 4f * Mathf.PI;
            float r = 0.15f * Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(u * 6f));
            return home + right * (r * Mathf.Sin(a)) + up * (r * (1f - Mathf.Cos(a)) * 0.8f);
        }
        if (t < StepsEnd)
        {
            caption = "Step changes: the arm lags because commands are rate-limited to 0.05 rad/step";
            Vector3[] steps =
            {
                home + right * 0.22f,
                home - right * 0.18f + up * 0.18f,
                home + up * -0.12f + outward * 0.15f,
                home + right * 0.1f + up * 0.25f,
                home,
            };
            int k = Mathf.Min(steps.Length - 1, (int)((t - CircleEnd) / 2f));
            return steps[k];
        }
        if (t < ReachEnd)
        {
            caption = "Out of reach: damped least squares stretches toward it without oscillating";
            Vector3 far = basePos + right * 1.2f + up * 0.9f;   // to the side, well past the ~0.8 m reach
            float u = (t - StepsEnd) / (ReachEnd - StepsEnd);
            float w = u < 0.25f ? Mathf.SmoothStep(0f, 1f, u / 0.25f)
                    : u < 0.75f ? 1f
                    : Mathf.SmoothStep(1f, 0f, (u - 0.75f) / 0.25f);
            return Vector3.Lerp(home, far, w);
        }
        caption = "Back home";
        return home;
    }

    void OnGUI()
    {
        if (!showCaptions || t0 < 0f || string.IsNullOrEmpty(caption)) return;
        float s = Screen.height / 1080f;
        float t = Time.time - t0;
        if (t < Settle)
        {
            var title = new GUIStyle(GUI.skin.label) { fontSize = Mathf.RoundToInt(46 * s), alignment = TextAnchor.UpperCenter, fontStyle = FontStyle.Bold };
            var sub = new GUIStyle(title) { fontSize = Mathf.RoundToInt(28 * s), fontStyle = FontStyle.Normal };
            title.normal.textColor = sub.normal.textColor = new Color(0.1f, 0.12f, 0.16f);
            GUI.Label(new Rect(0, 50 * s, Screen.width, 70 * s), "Learned dynamics + IK for a 7-DOF arm", title);
            GUI.Label(new Rect(0, 115 * s, Screen.width, 50 * s),
                "KUKA iiwa 14 in MuJoCo · neural world model · CMA-ES controller · damped-least-squares IK", sub);
        }
        var style = new GUIStyle(GUI.skin.label)
        {
            fontSize = Mathf.RoundToInt(34 * s),
            alignment = TextAnchor.MiddleCenter,
            wordWrap = true,
        };
        style.normal.textColor = Color.white;
        float h = 90 * s;
        var rect = new Rect(0, Screen.height - h - 40 * s, Screen.width, h);
        var old = GUI.color;
        GUI.color = new Color(0f, 0f, 0f, 0.55f);
        GUI.DrawTexture(new Rect(Screen.width * 0.08f, rect.y, Screen.width * 0.84f, h), Texture2D.whiteTexture);
        GUI.color = old;
        GUI.Label(rect, caption, style);
    }
}
