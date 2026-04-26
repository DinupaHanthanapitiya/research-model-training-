/**
 * Firebase Firestore Service Layer
 * =================================
 * Manages all Firestore CRUD operations for the admin dashboard.
 *
 * Collections:
 *   - sessions      : top-level analysis sessions (groups an upload + predictions)
 *   - uploads        : dataset upload records with SMOTE balance info
 *   - predictions    : individual contract prediction results
 *   - dashboardStats : cached aggregate stats for the dashboard
 */

import {
  collection,
  doc,
  addDoc,
  setDoc,
  getDoc,
  getDocs,
  updateDoc,
  deleteDoc,
  query,
  orderBy,
  limit,
  where,
  serverTimestamp,
  Timestamp,
  increment,
  writeBatch,
} from 'firebase/firestore';
import { db } from '../firebase';

// ────────────────────────────────────────────
//  Collection references
// ────────────────────────────────────────────
const uploadsCol     = () => collection(db, 'uploads');
const predictionsCol = () => collection(db, 'predictions');
const sessionsCol    = () => collection(db, 'sessions');
const statsDoc       = () => doc(db, 'meta', 'dashboardStats');

// ────────────────────────────────────────────
//  SESSIONS
// ────────────────────────────────────────────

/** Create a new analysis session. Returns the session ID. */
export async function createSession(adminUid) {
  const ref = await addDoc(sessionsCol(), {
    adminUid,
    status: 'created',
    createdAt: serverTimestamp(),
    updatedAt: serverTimestamp(),
    uploadId: null,
    totalPredictions: 0,
  });
  return ref.id;
}

/** Update session fields. */
export async function updateSession(sessionId, data) {
  await updateDoc(doc(db, 'sessions', sessionId), {
    ...data,
    updatedAt: serverTimestamp(),
  });
}

/** Get the most recent sessions. */
export async function getRecentSessions(maxCount = 10) {
  const q = query(sessionsCol(), orderBy('createdAt', 'desc'), limit(maxCount));
  const snap = await getDocs(q);
  return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
}

// ────────────────────────────────────────────
//  UPLOADS
// ────────────────────────────────────────────

/** Save an upload record. Returns the upload doc ID. */
export async function saveUploadRecord(uploadData) {
  const ref = await addDoc(uploadsCol(), {
    ...uploadData,
    createdAt: serverTimestamp(),
  });

  // bump dashboard stats
  await bumpDashStats({ totalUploads: increment(1) });

  return ref.id;
}

/** Get all uploads, newest first. */
export async function getUploads(maxCount = 50) {
  const q = query(uploadsCol(), orderBy('createdAt', 'desc'), limit(maxCount));
  const snap = await getDocs(q);
  return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
}

/** Get a single upload by ID. */
export async function getUploadById(uploadId) {
  const snap = await getDoc(doc(db, 'uploads', uploadId));
  return snap.exists() ? { id: snap.id, ...snap.data() } : null;
}

// ────────────────────────────────────────────
//  PREDICTIONS
// ────────────────────────────────────────────

/**
 * Save a batch of prediction results to Firestore.
 * @param {string}   sessionId  - parent session
 * @param {object[]} results    - array of prediction result objects
 * @returns {string[]} array of created doc IDs
 */
export async function savePredictions(sessionId, results) {
  const batch = writeBatch(db);
  const ids = [];

  for (const result of results) {
    const ref = doc(predictionsCol());
    batch.set(ref, {
      sessionId,
      index: result.index ?? null,
      prediction: result.prediction ?? null,
      label: result.label ?? null,
      confidence: result.confidence ?? null,
      confidenceQuality: result.confidence_quality ?? null,
      decisionOutcome: result.decision_outcome ?? null,
      riskLevel: result.risk_level ?? null,
      explanation: result.explanation ?? null,
      entropy: result.uncertainty?.entropy ?? null,
      margin: result.uncertainty?.margin ?? null,
      activeLearningTriggered: result.active_learning_triggered ?? false,
      technologyUsed: result.technology_used ?? null,
      accuracy: result.accuracy ?? null,
      probabilities: result.probabilities ?? null,
      codeSnippet: result.code_snippet ?? null,
      error: result.error ?? null,
      createdAt: serverTimestamp(),
    });
    ids.push(ref.id);
  }

  await batch.commit();

  // Aggregate stats: count successful predictions
  const successCount = results.filter((r) => !r.error).length;
  await bumpDashStats({
    totalPredictions: increment(successCount),
    totalErrors: increment(results.length - successCount),
  });

  return ids;
}

/** Get predictions for a session. */
export async function getPredictionsBySession(sessionId) {
  const q = query(
    predictionsCol(),
    where('sessionId', '==', sessionId),
    orderBy('index', 'asc')
  );
  const snap = await getDocs(q);
  return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
}

/** Get the most recent predictions across all sessions. */
export async function getRecentPredictions(maxCount = 50) {
  const q = query(predictionsCol(), orderBy('createdAt', 'desc'), limit(maxCount));
  const snap = await getDocs(q);
  return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
}

/** Get all predictions (no session filter). */
export async function getAllPredictions(maxCount = 200) {
  const q = query(predictionsCol(), orderBy('createdAt', 'desc'), limit(maxCount));
  const snap = await getDocs(q);
  return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
}

// ────────────────────────────────────────────
//  DASHBOARD STATS (meta/dashboardStats doc)
// ────────────────────────────────────────────

/** Get or create the dashboard stats document. */
export async function getDashboardStats() {
  const snap = await getDoc(statsDoc());
  if (snap.exists()) return snap.data();

  // First-time initialisation
  const initial = {
    totalUploads: 0,
    totalPredictions: 0,
    totalErrors: 0,
    lastUpdated: serverTimestamp(),
  };
  await setDoc(statsDoc(), initial);
  return initial;
}

/** Atomically bump dashboard stats using FieldValue.increment(). */
async function bumpDashStats(updates) {
  try {
    const snap = await getDoc(statsDoc());
    if (!snap.exists()) {
      await setDoc(statsDoc(), {
        totalUploads: 0,
        totalPredictions: 0,
        totalErrors: 0,
        lastUpdated: serverTimestamp(),
        ...updates,
      });
    } else {
      await updateDoc(statsDoc(), {
        ...updates,
        lastUpdated: serverTimestamp(),
      });
    }
  } catch (err) {
    console.error('Failed to update dashboard stats:', err);
  }
}

// ────────────────────────────────────────────
//  UTILITIES
// ────────────────────────────────────────────

/** Convert a Firestore Timestamp to a JS Date string. */
export function tsToString(ts) {
  if (!ts) return '';
  if (ts instanceof Timestamp) return ts.toDate().toLocaleString();
  if (ts.seconds) return new Date(ts.seconds * 1000).toLocaleString();
  return String(ts);
}

/** Delete a full session and its predictions. */
export async function deleteSession(sessionId) {
  // Delete predictions
  const preds = await getPredictionsBySession(sessionId);
  const batch = writeBatch(db);
  preds.forEach((p) => batch.delete(doc(db, 'predictions', p.id)));
  batch.delete(doc(db, 'sessions', sessionId));
  await batch.commit();
}
