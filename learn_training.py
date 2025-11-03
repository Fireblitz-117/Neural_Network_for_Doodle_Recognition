"""
🎓 LEARN HOW NEURAL NETWORK TRAINING WORKS
Interactive Tutorial - Step by Step!

This script will walk you through EXACTLY how the neural network trains,
explaining each step so you understand what's happening!
"""

import numpy as np
from neural_network import NeuralNetwork, one_hot_encode
import time

def pause(message="Press Enter to continue..."):
    """Pause and wait for user."""
    input(f"\n{message}")

def print_section(title):
    """Print a section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def explain_data_preparation():
    """Step 1: Explain data preparation."""
    print_section("STEP 1: PREPARING THE DATA")
    
    print("""
Let's start simple with just 4 training examples.
Each example is a tiny 4x4 image (16 pixels).

We'll create two categories:
  • "X" shape (diagonal lines)
  • "O" shape (circle-ish)
    """)
    
    # Create simple training data
    # X pattern
    X_pattern = np.array([
        [1, 0, 0, 1],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [1, 0, 0, 1]
    ])
    
    # O pattern
    O_pattern = np.array([
        [0, 1, 1, 0],
        [1, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 1, 1, 0]
    ])
    
    print("X Pattern:")
    for row in X_pattern:
        print("  " + "".join("█" if x else " " for x in row))
    
    print("\nO Pattern:")
    for row in O_pattern:
        print("  " + "".join("█" if x else " " for x in row))
    
    pause()
    
    print("\nNow we flatten these into 1D arrays (16 numbers each):")
    X_flat = X_pattern.flatten()
    O_flat = O_pattern.flatten()
    print(f"X flattened: {X_flat[:8]}... (16 numbers total)")
    print(f"O flattened: {O_flat[:8]}... (16 numbers total)")
    
    pause()
    
    print("\nWe create our training dataset:")
    X_train = np.array([X_flat, O_flat, X_flat * 0.9, O_flat * 0.8])  # Add slight variations
    y_train = np.array([0, 1, 0, 1])  # Labels: 0 = X, 1 = O
    
    print(f"  X_train shape: {X_train.shape} (4 examples, 16 features each)")
    print(f"  y_train shape: {y_train.shape} (4 labels)")
    print(f"  Labels: {y_train} (0=X, 1=O)")
    
    pause()
    
    print("\nOne-hot encoding the labels:")
    print("  Instead of [0, 1, 0, 1]")
    print("  We convert to:")
    y_train_one_hot = one_hot_encode(y_train, 2)
    print(f"  {y_train_one_hot}")
    print("\n  Each row is [probability_of_X, probability_of_O]")
    print("  [1, 0] means '100% sure it's X'")
    print("  [0, 1] means '100% sure it's O'")
    
    pause()
    
    return X_train, y_train_one_hot, y_train


def explain_network_creation():
    """Step 2: Explain network creation."""
    print_section("STEP 2: CREATING THE NEURAL NETWORK")
    
    print("""
We need to create a neural network with:
  • INPUT LAYER:  16 neurons (one for each pixel)
  • HIDDEN LAYER: 8 neurons (processes the patterns)
  • OUTPUT LAYER: 2 neurons (one for X, one for O)

Think of it like this:
    """)
    
    print("    Input (16 pixels)")
    print("         ↓")
    print("    [16 neurons]")
    print("         ↓")
    print("    Hidden Layer")
    print("    [8 neurons] ← These learn to detect features!")
    print("         ↓")
    print("    Output Layer")
    print("    [2 neurons] ← X probability, O probability")
    
    pause()
    
    print("\nCreating the network...")
    nn = NeuralNetwork([16, 8, 2], activation='sigmoid', learning_rate=0.5)
    
    print(f"\n✓ Network created!")
    print(f"  • Input layer: 16 neurons")
    print(f"  • Hidden layer: 8 neurons")
    print(f"  • Output layer: 2 neurons")
    print(f"  • Total connections (weights): {16*8 + 8*2} = {16*8 + 8*2}")
    
    pause()
    
    print("\nInitially, the weights are RANDOM!")
    print("The network doesn't know anything yet.")
    print("Let's look at some initial weights:")
    print(f"  First 10 weights: {nn.weights[0].flatten()[:10]}")
    print("\nThese random numbers will be adjusted during training!")
    
    pause()
    
    return nn


def explain_forward_pass(nn, X_train):
    """Step 3: Explain forward propagation."""
    print_section("STEP 3: FORWARD PASS (Making a Prediction)")
    
    print("""
Let's see what happens when we feed the first example through the network!

This is called 'forward propagation' or 'forward pass'.
    """)
    
    sample = X_train[0:1]  # First example (X pattern)
    print("Input (X pattern):")
    print(sample.reshape(4, 4))
    
    pause()
    
    print("\n🔄 FORWARD PASS STEP-BY-STEP:")
    print("\nStep 1: Input → Hidden Layer")
    print("  • Multiply input by weights")
    print("  • Add bias")
    print("  • Apply activation function (sigmoid)")
    
    activations, weighted_inputs = nn.forward(sample)
    
    print(f"\n  Hidden layer activations: {activations[1][0][:5]}...")
    print("  (These are the 'features' the network detected)")
    
    pause()
    
    print("\nStep 2: Hidden Layer → Output")
    print("  • Multiply hidden activations by weights")
    print("  • Add bias")
    print("  • Apply softmax (converts to probabilities)")
    
    output = activations[-1][0]
    print(f"\n  Raw output: {output}")
    print(f"  Probability of X: {output[0]*100:.1f}%")
    print(f"  Probability of O: {output[1]*100:.1f}%")
    
    pause()
    
    print("\n❓ Is this correct?")
    print(f"  The network thinks this X pattern is:")
    print(f"    {output[0]*100:.1f}% likely to be X")
    print(f"    {output[1]*100:.1f}% likely to be O")
    print("\n  But we KNOW it's 100% X!")
    print("  The network is wrong because weights are random!")
    
    pause()
    
    return output


def explain_loss_calculation(output, y_true):
    """Step 4: Explain loss calculation."""
    print_section("STEP 4: CALCULATING THE ERROR (Loss)")
    
    print("""
We need to measure HOW WRONG the network is.
This is called the 'loss' or 'error'.
    """)
    
    print(f"Network's prediction: {output}")
    print(f"Correct answer:       {y_true[0]}")
    
    pause()
    
    print("\nWe use 'Cross-Entropy Loss':")
    print("  • If prediction is close to correct: small loss")
    print("  • If prediction is far from correct: large loss")
    
    # Calculate loss
    epsilon = 1e-15
    output_clipped = np.clip(output, epsilon, 1 - epsilon)
    loss = -np.sum(y_true[0] * np.log(output_clipped))
    
    print(f"\n  Loss = {loss:.4f}")
    
    if loss > 1.0:
        print("  ⚠️  HIGH LOSS - Network is very wrong!")
    elif loss > 0.5:
        print("  ⚠️  MEDIUM LOSS - Network is somewhat wrong")
    else:
        print("  ✓ LOW LOSS - Network is doing okay!")
    
    pause()
    
    print("\n💡 The goal of training:")
    print("  MINIMIZE this loss by adjusting the weights!")
    
    pause()


def explain_backpropagation(nn, sample, y_true):
    """Step 5: Explain backpropagation."""
    print_section("STEP 5: BACKPROPAGATION (Learning from Mistakes)")
    
    print("""
This is the MAGIC of neural networks!

Backpropagation calculates HOW MUCH each weight contributed to the error.
Then we adjust the weights to reduce the error.
    """)
    
    pause()
    
    print("\n🔄 BACKPROPAGATION STEP-BY-STEP:")
    print("\n1. Calculate how wrong the output is")
    print("2. Work backwards through the network")
    print("3. Calculate gradient (direction to adjust) for each weight")
    print("4. Adjust weights in the direction that reduces error")
    
    pause()
    
    # Do forward pass
    activations, weighted_inputs = nn.forward(sample)
    
    # Do backward pass
    print("\nCalculating gradients...")
    weight_gradients, bias_gradients = nn.backward(activations, weighted_inputs, y_true)
    
    print(f"\n✓ Gradients calculated!")
    print(f"  • Gradient for first weight: {weight_gradients[0][0][0]:.6f}")
    print(f"  • This tells us which direction to move the weight")
    
    pause()
    
    print("\n📊 Understanding gradients:")
    print("  • POSITIVE gradient → Decrease this weight")
    print("  • NEGATIVE gradient → Increase this weight")
    print("  • LARGE gradient → This weight has big effect")
    print("  • SMALL gradient → This weight has small effect")
    
    pause()


def explain_weight_update(nn, weight_gradients, bias_gradients):
    """Step 6: Explain weight updates."""
    print_section("STEP 6: UPDATING THE WEIGHTS")
    
    print("""
Now we adjust the weights to make the network better!

Formula: new_weight = old_weight - (learning_rate × gradient)
    """)
    
    # Show before weights
    old_weight = nn.weights[0][0][0]
    print(f"Example weight BEFORE update: {old_weight:.6f}")
    
    pause()
    
    print("\nApplying the update...")
    gradient = weight_gradients[0][0][0]
    learning_rate = nn.learning_rate
    
    print(f"  • Gradient: {gradient:.6f}")
    print(f"  • Learning rate: {learning_rate}")
    print(f"  • Change: {learning_rate} × {gradient:.6f} = {learning_rate * gradient:.6f}")
    
    # Update weights
    nn.update_parameters(weight_gradients, bias_gradients)
    
    new_weight = nn.weights[0][0][0]
    print(f"\nExample weight AFTER update: {new_weight:.6f}")
    print(f"  Change: {new_weight - old_weight:.6f}")
    
    pause()
    
    print("\n✨ The weight has been adjusted!")
    print("  The network is now SLIGHTLY better at recognizing X and O")
    print("  But we need to repeat this process MANY times!")
    
    pause()


def explain_training_loop():
    """Step 7: Explain the full training process."""
    print_section("STEP 7: THE FULL TRAINING PROCESS")
    
    print("""
Now we put it all together and train for real!

One EPOCH = going through all training examples once
We'll train for multiple epochs to let the network learn.
    """)
    
    pause()
    
    print("\n🔄 TRAINING LOOP:")
    print("""
    FOR each epoch:
        FOR each training example:
            1. Forward pass (make prediction)
            2. Calculate loss (how wrong?)
            3. Backward pass (calculate gradients)
            4. Update weights (learn!)
        END
        Show accuracy
    END
    """)
    
    pause()
    
    print("\nLet's train for real and watch it learn!")
    print("We'll train for 100 epochs...")
    
    pause("\nPress Enter to start training!")
    
    # Create fresh network and data
    X_pattern = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1]]).flatten()
    O_pattern = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]).flatten()
    
    X_train = np.array([
        X_pattern, O_pattern, 
        X_pattern * 0.9, O_pattern * 0.8,
        X_pattern * 1.1, O_pattern * 0.95,
        X_pattern * 0.85, O_pattern * 1.05
    ])
    y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_train_one_hot = one_hot_encode(y_train, 2)
    
    nn = NeuralNetwork([16, 8, 2], activation='sigmoid', learning_rate=0.5)
    
    print("\n" + "="*70)
    print("🎓 TRAINING IN PROGRESS...")
    print("="*70)
    
    # Train
    nn.train(X_train, y_train_one_hot, epochs=100, batch_size=4, verbose=True)
    
    pause("\nTraining complete! Press Enter to see results...")


def explain_results(nn, X_train, y_train):
    """Step 8: Show and explain results."""
    print_section("STEP 8: TESTING THE TRAINED NETWORK")
    
    print("""
Let's see how well the network learned!
We'll test it on the training examples.
    """)
    
    X_pattern = X_train[0]
    O_pattern = X_train[1]
    
    print("\nTest 1: X Pattern")
    print(X_pattern.reshape(4, 4))
    output = nn.calculate_outputs(X_pattern.reshape(1, -1))[0]
    pred = np.argmax(output)
    print(f"\nNetwork's prediction:")
    print(f"  Probability of X: {output[0]*100:.1f}%")
    print(f"  Probability of O: {output[1]*100:.1f}%")
    print(f"  Predicted: {'X' if pred == 0 else 'O'}")
    print(f"  Correct answer: X")
    print(f"  Result: {'✓ CORRECT!' if pred == 0 else '✗ Wrong'}")
    
    pause()
    
    print("\nTest 2: O Pattern")
    print(O_pattern.reshape(4, 4))
    output = nn.calculate_outputs(O_pattern.reshape(1, -1))[0]
    pred = np.argmax(output)
    print(f"\nNetwork's prediction:")
    print(f"  Probability of X: {output[0]*100:.1f}%")
    print(f"  Probability of O: {output[1]*100:.1f}%")
    print(f"  Predicted: {'X' if pred == 0 else 'O'}")
    print(f"  Correct answer: O")
    print(f"  Result: {'✓ CORRECT!' if pred == 1 else '✗ Wrong'}")
    
    pause()
    
    # Overall accuracy
    accuracy = nn.evaluate(X_train, y_train)
    print(f"\n📊 OVERALL ACCURACY: {accuracy:.1f}%")
    
    if accuracy >= 90:
        print("  🎉 Excellent! The network learned very well!")
    elif accuracy >= 70:
        print("  👍 Good! The network learned reasonably well")
    else:
        print("  🤔 Not great - might need more training or better data")


def explain_key_concepts():
    """Final: Explain key takeaways."""
    print_section("KEY CONCEPTS - WHAT YOU LEARNED")
    
    print("""
🎓 You just learned the complete training process!

1. DATA PREPARATION
   • Convert images to numbers
   • Create input-output pairs
   • One-hot encode labels

2. NETWORK ARCHITECTURE
   • Input layer (receives data)
   • Hidden layers (learns features)
   • Output layer (makes predictions)

3. FORWARD PASS
   • Data flows through network
   • Each layer transforms the data
   • Output is a prediction

4. LOSS CALCULATION
   • Measure how wrong the prediction is
   • Higher loss = worse prediction
   • Goal: minimize loss

5. BACKPROPAGATION
   • Calculate gradients (how to improve)
   • Work backwards through network
   • Find which weights need adjustment

6. WEIGHT UPDATE
   • Adjust weights using gradients
   • Move in direction that reduces error
   • Learning rate controls step size

7. TRAINING LOOP
   • Repeat forward + backward many times
   • Network gradually improves
   • Monitor accuracy to track progress

8. TESTING
   • Evaluate on examples
   • Check if network learned correctly
   • Measure final accuracy
    """)
    
    pause()
    
    print("\n💡 IMPORTANT POINTS:")
    print("""
• More data = better learning
• More epochs = more learning (but can overfit)
• Learning rate too high = unstable
• Learning rate too low = slow learning
• Hidden layers = ability to learn complex patterns
• Training is an iterative process
    """)
    
    pause()


def main():
    """Run the complete interactive tutorial."""
    print("\n" + "="*70)
    print("  🎓 NEURAL NETWORK TRAINING - INTERACTIVE TUTORIAL")
    print("="*70)
    print("""
Welcome! This tutorial will teach you EXACTLY how neural networks train.

You'll learn:
  • How data is prepared
  • How the network makes predictions (forward pass)
  • How the network learns from mistakes (backpropagation)
  • How weights are updated
  • How to monitor training progress

This is hands-on - you'll see real numbers and watch the network learn!
    """)
    
    input("\nReady to learn? Press Enter to start...")
    
    try:
        # Step by step
        X_train, y_train_one_hot, y_train = explain_data_preparation()
        nn = explain_network_creation()
        output = explain_forward_pass(nn, X_train)
        explain_loss_calculation(output, y_train_one_hot)
        explain_backpropagation(nn, X_train[0:1], y_train_one_hot[0:1])
        
        # Get fresh gradients for update demo
        activations, weighted_inputs = nn.forward(X_train[0:1])
        weight_gradients, bias_gradients = nn.backward(activations, weighted_inputs, y_train_one_hot[0:1])
        explain_weight_update(nn, weight_gradients, bias_gradients)
        
        explain_training_loop()
        
        # Create test network
        X_pattern = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1]]).flatten()
        O_pattern = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]).flatten()
        X_test = np.array([X_pattern, O_pattern, X_pattern * 0.9, O_pattern * 0.8])
        y_test = np.array([0, 1, 0, 1])
        
        nn_trained = NeuralNetwork([16, 8, 2], activation='sigmoid', learning_rate=0.5)
        y_test_one_hot = one_hot_encode(y_test, 2)
        nn_trained.train(X_test, y_test_one_hot, epochs=50, batch_size=4, verbose=False)
        
        explain_results(nn_trained, X_test, y_test)
        explain_key_concepts()
        
        print("\n" + "="*70)
        print("  🎉 TUTORIAL COMPLETE!")
        print("="*70)
        print("""
Congratulations! You now understand how neural networks train!

Next steps:
  1. Run the doodle training: python train_doodle_model.py
  2. Watch it train on real data
  3. Try changing parameters (learning rate, epochs, layers)
  4. Experiment and learn more!

The more you practice, the better you'll understand! 🧠🚀
        """)
        
    except KeyboardInterrupt:
        print("\n\nTutorial interrupted. Come back anytime!")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
