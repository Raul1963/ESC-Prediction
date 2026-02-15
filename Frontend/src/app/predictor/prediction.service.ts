import {inject, Injectable} from '@angular/core';
import {HttpClient} from "@angular/common/http";
import {Observable} from "rxjs";

export interface PredictionResponse {
  prediction: string;
  confidence: number;
}


@Injectable({
  providedIn: 'root',
})
export class PredictionService {
  private http = inject(HttpClient);
  private apiUrl = 'http://localhost:3000/api/predict';

  predict(file: File): Observable<PredictionResponse> {
    const formData = new FormData();
    formData.append('sound_file', file);

    return this.http.post<PredictionResponse>(this.apiUrl, formData);
  }
}
