import pickle


def chech_overfitting(history):
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"Train acc: {final_train_acc:.2f} | Val acc: {final_val_acc:.2f}")

    if final_train_acc - final_val_acc > 0.10:
        print("Posibil overfitting.")


def safe_history(history, path):
    with open(path, "wb") as f:
        pickle.dump(history.history, f)
