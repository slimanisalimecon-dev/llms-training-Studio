import type { User } from 'firebase/auth';
import {
  collection,
  doc,
  getDoc,
  getDocs,
  limit,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
} from 'firebase/firestore';
import { db, handleFirestoreError, OperationType } from '../firebase';
import type { RegisteredModel } from '../types';

const ID_RE = /^[a-zA-Z0-9_-]+$/;

function sanitizeId(raw: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, '-').slice(0, 120);
  return ID_RE.test(cleaned) ? cleaned : `id-${Date.now()}`;
}

export async function syncUserProfile(user: User): Promise<void> {
  if (!user.emailVerified || !user.email) return;
  const userId = sanitizeId(user.uid);
  const path = `users/${userId}`;
  const ref = doc(db, 'users', userId);
  try {
    const snap = await getDoc(ref);
    const displayName = (user.displayName || user.email.split('@')[0] || 'Researcher').slice(0, 100);
    if (!snap.exists()) {
      await setDoc(ref, {
        uid: userId,
        displayName,
        email: user.email.slice(0, 180),
        role: 'member',
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    } else {
      const existingName = snap.data().displayName;
      if (existingName !== displayName) {
        await updateDoc(ref, {
          displayName,
          updatedAt: serverTimestamp(),
        });
      }
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function syncArtifactToCloud(
  user: User,
  projectId: string,
  model: RegisteredModel
): Promise<void> {
  if (!user.emailVerified) return;
  const uid = sanitizeId(user.uid);
  const safeProj = sanitizeId(projectId);
  const safeArtifact = sanitizeId(model.id);

  // Ensure parent project doc exists first (Master Gate invariant)
  const projPath = `projects/${safeProj}`;
  const projRef = doc(db, 'projects', safeProj);
  try {
    const projSnap = await getDoc(projRef);
    if (!projSnap.exists()) {
      await setDoc(projRef, {
        ownerId: uid,
        name: 'Cloud Workspace',
        description: 'Synced Unsloth Cloud Studio workspace project.',
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, projPath);
  }

  const artPath = `projects/${safeProj}/artifacts/${safeArtifact}`;
  try {
    await setDoc(doc(db, 'projects', safeProj, 'artifacts', safeArtifact), {
      ownerId: uid,
      projectId: safeProj,
      name: model.name.slice(0, 120),
      baseModelId: model.baseModelId.slice(0, 180),
      method: model.method,
      provenance:
        model.version.includes('imported') ? 'Imported Real Artifact' : 'Registered Metadata',
      createdAt: serverTimestamp(),
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, artPath);
  }
}

export async function listUserCloudProjects(user: User) {
  const uid = sanitizeId(user.uid);
  const path = 'projects';
  try {
    const q = query(collection(db, path), where('ownerId', '==', uid), limit(50));
    const snap = await getDocs(q);
    return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}
