const squatCounterEl = document.getElementById("squatCount")
const pushupCounterEl = document.getElementById("pushupCount")
const video = document.getElementById("video");
const canvas = document.getElementById("output");
const ctx = canvas.getContext("2d");

let model;
let squatCount = 0;
let squatState = "up"; //up | down
let pushupCount = 0;
let pushupState = "up"; // up | down



async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;

  return new Promise(resolve => {
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      resolve();
    };
  });
}


async function loadModel() {
    model = await tf.loadGraphModel(
        "https://tfhub.dev/google/tfjs-model/movenet/singlepose/lightning/1",
        { fromTFHub: true }
    );
}

function getAngle(a, b, c) {
    const ab = { x: a.x - b.x, y: a.y - b.y };
    const cb = { x: c.x - b.x, y: c.y - b.y };

    const dot = ab.x * cb.x + ab.y * cb.y;
    const magAB = Math.hypot(ab.x, ab.y);
    const magCB = Math.hypot(cb.x, cb.y);

    return Math.acos(dot / (magAB * magCB)) * (180 / Math.PI);
}

function drawKeyPoints(keyPoints) {
    keyPoints.forEach(([y, x, score]) => {
        if (score > 0.4) {
            ctx.beginPath();
            ctx.arc(x * canvas.width, y * canvas.height, 5, 0, 2 * Math.PI);
            ctx.fillStyle = "red";
            ctx.fill();
        }
    });
}

//hip code

function countSquats(keyPoints) {
    // Hip, knee, ankle (right leg)
    const hip = keyPoints[12];
    const knee = keyPoints[14];
    const ankle = keyPoints[16];

    if (!hip || !knee || !ankle) return;

    const angle = getAngle(
        { x: hip[1], y: hip[0] },
        { x: knee[1], y: knee[0] },
        { x: ankle[1], y: ankle[0] }
    );

    if (angle < 90 && squatState === "up") {
        squatState = "down";
    }

    if (angle > 160 && squatState === "down") {
        squatState = "up";
        squatCount++;
    squatCounterEl.textContent = squatCount;
    }
}

//push up
function countPushups(keyPoints) {
  const shoulder = keyPoints[6]; // right shoulder
  const elbow = keyPoints[8];    // right elbow
  const wrist = keyPoints[10];   // right wrist

  if (
    shoulder[2] < 0.4 ||
    elbow[2] < 0.4 ||
    wrist[2] < 0.4
  ) return;

  const angle = getAngle(
    { x: shoulder[1], y: shoulder[0] },
    { x: elbow[1], y: elbow[0] },
    { x: wrist[1], y: wrist[0] }
  );

  // DOWN position
  if (angle < 70 && pushupState === "up") {
    pushupState = "down";
  }

  // UP position → count
  if (angle > 160 && pushupState === "down") {
    pushupState = "up";
    pushupCount++;
    pushupCounterEl.textContent = pushupCount;
  }
}


//skeleton

const SKELETON = [
  [5, 7], [7, 9],     // left arm
  [6, 8], [8, 10],   // right arm
  [5, 6],            // shoulders
  [5, 11], [6, 12],  // torso
  [11, 12],
  [11, 13], [13, 15], // left leg
  [12, 14], [14, 16]  // right leg
];

function drawSkeleton(keyPoints) {
  ctx.strokeStyle = "#00ff00";
  ctx.lineWidth = 4;

  SKELETON.forEach(([a, b]) => {
    const kp1 = keyPoints[a];
    const kp2 = keyPoints[b];

    if (kp1[2] > 0.2 && kp2[2] > 0.2) {
      ctx.beginPath();
      ctx.moveTo(kp1[1] * canvas.width, kp1[0] * canvas.height);
      ctx.lineTo(kp2[1] * canvas.width, kp2[0] * canvas.height);
      ctx.stroke();
    }
  });
}


//main frame
async function detectPose() {
  ctx.fillStyle = "yellow"
  ctx.font = "24px Arial"
  ctx.fillText(`Squats: ${squatCount}`, 20, 40)
  ctx.fillText(`Push-ups: ${pushupCount}`, 20, 70)
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  const input = tf.browser
    .fromPixels(video)
    .resizeBilinear([192, 192])
    .expandDims(0)
    .toInt();

  const output = model.execute(input);
  const pose = await output.array();
  const keyPoints = pose[0][0];

  drawSkeleton(keyPoints);   // 🦴 bones
  drawKeyPoints(keyPoints);  // 🔴 joints

  countSquats(keyPoints);    // 🏋️ squat counter
  countPushups(keyPoints);   // 💪 push-up counter

  requestAnimationFrame(detectPose);
}


(async () => {
    await setupCamera();
    await loadModel();
    detectPose();
})();
