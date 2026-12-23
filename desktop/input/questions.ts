import type {ApprovalAnswer, ApprovalRequest} from '../contracts';

export interface Question {
  id: string;
  title: string;
  text: string;
  yes: string;
  no: string;
}

const WORDS_FOR_AN_ACTION: Record<string, Pick<Question, 'title' | 'yes' | 'no'>> = {
  'memory.share': {title: '這件事可以告訴 MUSE 嗎？', yes: '可以', no: '只留在這台電腦'},
};
const WORDS_FOR_THE_REST = {title: '可以做這件事嗎？', yes: '可以', no: '不要'};

function shown(request: ApprovalRequest): Question {
  const words = WORDS_FOR_AN_ACTION[request.action] ?? WORDS_FOR_THE_REST;
  const from = request.asked_by === 'muse' ? 'MUSE 那邊想請我做一件事。' : '';
  return {...words, id: request.approval_id, title: from + words.title, text: request.target};
}

export class Questions {
  private readonly waiting: ApprovalRequest[] = [];

  constructor(
    private readonly parts: {
      show(question: Question | null): void;
      answer(answer: ApprovalAnswer): void;
    },
  ) {}

  ask(request: ApprovalRequest): void {
    this.waiting.push(request);
    if (this.waiting.length === 1) this.show();
  }

  reply(id: string, approved: boolean): void {
    const request = this.waiting[0];
    if (request?.approval_id !== id) return;
    const {approval_id, digest} = request;
    this.parts.answer({schema_version: 1, type: 'ApprovalAnswer', approval_id, digest, approved});
    this.closed(id);
  }

  closed(id: string): void {
    const at = this.waiting.findIndex((request) => request.approval_id === id);
    if (at < 0) return;
    this.waiting.splice(at, 1);
    if (at === 0) this.show();
  }

  clear(): void {
    if (this.waiting.splice(0).length) this.show();
  }

  private show(): void {
    this.parts.show(this.waiting[0] ? shown(this.waiting[0]) : null);
  }
}
