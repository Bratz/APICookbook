import { Component, OnInit, signal } from '@angular/core';
import { HttpClient, HttpErrorResponse } from '@angular/common/http';

interface Bucket {
  name: string;
  count: number;
  amounts: { currency: string; amount: string }[];
}

@Component({
  selector: 'app-root',
  templateUrl: './app.html',
})
export class App implements OnInit {
  protected readonly asOf = signal('2030-07-01');
  protected readonly loading = signal(false);
  protected readonly error = signal('');
  protected readonly buckets = signal<Bucket[]>([]);
  protected readonly total = signal(0);

  constructor(private http: HttpClient) {}

  ngOnInit() {
    this.load();
  }

  protected onDate(value: string) {
    this.asOf.set(value);
    if (value) this.load();
  }

  protected load() {
    this.loading.set(true);
    this.error.set('');
    this.http.get<{ buckets: Bucket[] }>('/api/ladder', { params: { asOf: this.asOf() } }).subscribe({
      next: (r) => {
        this.buckets.set(r.buckets);
        this.total.set(r.buckets.reduce((n, b) => n + b.count, 0));
        this.loading.set(false);
      },
      error: (e: HttpErrorResponse) => {
        this.buckets.set([]);
        this.total.set(0);
        this.error.set(e.error?.message ?? 'The ladder could not be loaded.');
        this.loading.set(false);
      },
    });
  }

  protected count(n: number) {
    return `${n} ${n === 1 ? 'guarantee' : 'guarantees'}`;
  }

  protected money(a: { currency: string; amount: string }) {
    const [int, dec] = a.amount.split('.');
    return `${int.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}.${dec ?? '00'} ${a.currency}`;
  }
}
