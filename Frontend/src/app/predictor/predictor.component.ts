import {Component, inject, signal} from '@angular/core';
import {PredictionResponse, PredictionService} from "./prediction.service";
import {PercentPipe} from "@angular/common";

@Component({
  selector: 'app-predictor',
  imports: [PercentPipe],
  templateUrl: './predictor.component.html',
  styleUrl: './predictor.component.css',
})
export class PredictorComponent {
  private predictionService = inject(PredictionService);

  // Using Signals for reactive state
  selectedFile = signal<File | null>(null);
  predictionResult = signal<PredictionResponse | null>(null);
  errorMessage = signal<string>('');
  isLoading = signal<boolean>(false);

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    if (input.files && input.files.length > 0) {
      this.selectedFile.set(input.files[0]);
      this.predictionResult.set(null);
      this.errorMessage.set('');
    }
  }

  onUpload(): void {
    const file = this.selectedFile();
    if (!file) {
      this.errorMessage.set('Please select a WAV file first.');
      return;
    }

    this.isLoading.set(true);
    this.errorMessage.set('');
    this.predictionResult.set(null);

    this.predictionService.predict(file).subscribe({
      next: (response) => {
        this.predictionResult.set(response);
        this.isLoading.set(false);
      },
      error: (error) => {
        console.error('Prediction error:', error);
        this.errorMessage.set('Failed to get prediction from the server.');
        this.isLoading.set(false);
      }
    });
  }
}
