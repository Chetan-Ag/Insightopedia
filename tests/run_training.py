import sys
sys.path.insert(0, '.')
from src.models.trainer import train_all_models

def main():
    print('=== STARTING AAPL TRAINING ===')
    try:
        train_all_models('AAPL')
        print('=== TRAINING COMPLETED SUCCESSFULLY ===')
    except Exception as e:
        print(f'Training failed: {e}')
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()