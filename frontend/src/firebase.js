import { initializeApp } from 'firebase/app';
import { getFirestore } from 'firebase/firestore';
import {
  getAuth,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  signOut,
  onAuthStateChanged,
} from 'firebase/auth';

// Firebase configuration
const firebaseConfig = {
  apiKey: "AIzaSyC_hHnAAuaqLEUhpx0pO9QSTjGXEWcWUJw",
  authDomain: "research-implementation-4383c.firebaseapp.com",
  projectId: "research-implementation-4383c",
  storageBucket: "research-implementation-4383c.firebasestorage.app",
  messagingSenderId: "632392120650",
  appId: "1:632392120650:web:cbb46947cf02b2180fe9b3",
  measurementId: "G-6L8X4JN32V",
};

// Initialize Firebase
const app = initializeApp(firebaseConfig);

// Firestore database
export const db = getFirestore(app);

// Firebase Auth
export const auth = getAuth(app);

// Auth helpers
export const loginAdmin = (email, password) =>
  signInWithEmailAndPassword(auth, email, password);

export const createAdmin = (email, password) =>
  createUserWithEmailAndPassword(auth, email, password);

export const logoutAdmin = () => signOut(auth);

export const onAuthChange = (callback) => onAuthStateChanged(auth, callback);

export default app;
