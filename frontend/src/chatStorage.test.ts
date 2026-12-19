import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  CHAT_MESSAGES_STORAGE_KEY,
  clearStoredMessages,
  getOrCreateSessionId,
  loadStoredMessages,
  resetSessionId,
  saveStoredMessages,
  StorageLike,
} from './chatStorage';

function createMemoryStorage(): StorageLike {
  const store = new Map<string, string>();
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, value);
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
  };
}

describe('chatStorage', () => {
  it('saves and restores messages with Date timestamps', () => {
    const storage = createMemoryStorage();
    const t1 = new Date('2026-12-19T10:00:00.000Z');
    const t2 = new Date('2026-12-19T10:00:05.000Z');
    saveStoredMessages(storage, [
      { id: 'welcome', type: 'ai', content: 'Hello', timestamp: t1 },
      { id: 'u1', type: 'user', content: 'EEG', timestamp: t2 },
    ]);

    const loaded = loadStoredMessages(storage);
    assert.ok(loaded !== null);
    assert.equal(loaded.length, 2);
    assert.equal(loaded[0].id, 'welcome');
    assert.equal(loaded[1].content, 'EEG');
    assert.ok(loaded[0].timestamp instanceof Date);
    assert.equal(loaded[0].timestamp.toISOString(), t1.toISOString());
    assert.equal(loaded[1].timestamp.toISOString(), t2.toISOString());
  });

  it('returns null for empty, missing, or corrupt storage', () => {
    const storage = createMemoryStorage();
    assert.equal(loadStoredMessages(storage), null);

    storage.setItem(CHAT_MESSAGES_STORAGE_KEY, 'not-valid-json');
    assert.equal(loadStoredMessages(storage), null);

    storage.setItem(CHAT_MESSAGES_STORAGE_KEY, '[]');
    assert.equal(loadStoredMessages(storage), null);
  });

  it('clears stored messages and resets session id', () => {
    const storage = createMemoryStorage();
    saveStoredMessages(storage, [
      { id: 'u1', type: 'user', content: 'fMRI', timestamp: new Date() },
    ]);
    const sid1 = getOrCreateSessionId(storage);
    assert.equal(getOrCreateSessionId(storage), sid1);

    clearStoredMessages(storage);
    assert.equal(loadStoredMessages(storage), null);

    const sid2 = resetSessionId(storage);
    assert.notEqual(sid2, sid1);
  });
});
