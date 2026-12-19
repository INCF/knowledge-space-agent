export interface ChatMessageItem {
  id: string;
  type: 'user' | 'ai' | 'error';
  content: string;
  timestamp: Date;
}

export const CHAT_MESSAGES_STORAGE_KEY = 'chatMessages';
export const CHAT_SESSION_STORAGE_KEY = 'chatSessionId';

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function isValidMessageType(value: unknown): value is ChatMessageItem['type'] {
  return value === 'user' || value === 'ai' || value === 'error';
}

export function loadStoredMessages(storage: StorageLike): ChatMessageItem[] | null {
  try {
    const raw = storage.getItem(CHAT_MESSAGES_STORAGE_KEY);
    if (!raw) return null;

    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed) || parsed.length === 0) return null;

    const messages: ChatMessageItem[] = [];
    for (const item of parsed) {
      if (
        typeof item === 'object' &&
        item !== null &&
        typeof (item as Record<string, unknown>).id === 'string' &&
        isValidMessageType((item as Record<string, unknown>).type) &&
        typeof (item as Record<string, unknown>).content === 'string'
      ) {
        const record = item as Record<string, unknown>;
        const rawTime = record.timestamp;
        const parsedDate =
          typeof rawTime === 'string' || typeof rawTime === 'number'
            ? new Date(rawTime)
            : new Date();
        const timestamp = Number.isNaN(parsedDate.getTime()) ? new Date() : parsedDate;

        messages.push({
          id: record.id as string,
          type: record.type as ChatMessageItem['type'],
          content: record.content as string,
          timestamp,
        });
      }
    }

    return messages.length > 0 ? messages : null;
  } catch {
    return null;
  }
}

export function saveStoredMessages(storage: StorageLike, messages: ChatMessageItem[]): void {
  try {
    storage.setItem(CHAT_MESSAGES_STORAGE_KEY, JSON.stringify(messages));
  } catch {
    // Ignore storage quota / private-browsing failures
  }
}

export function clearStoredMessages(storage: StorageLike): void {
  try {
    storage.removeItem(CHAT_MESSAGES_STORAGE_KEY);
  } catch {
    // Ignore storage access failures
  }
}

export function getOrCreateSessionId(storage: StorageLike): string {
  try {
    const existing = storage.getItem(CHAT_SESSION_STORAGE_KEY);
    if (existing) return existing;
    const created = `session-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    storage.setItem(CHAT_SESSION_STORAGE_KEY, created);
    return created;
  } catch {
    return 'default';
  }
}

export function resetSessionId(storage: StorageLike): string {
  try {
    storage.removeItem(CHAT_SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage access failures
  }
  return getOrCreateSessionId(storage);
}
