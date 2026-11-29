from fileinput import close

from Example import Example
import math
from MLP import MLP
import numpy as np
import random
from LetterConverter import LetterConverter
from Constants import Constants

def fill_examples_1():
    examples = [
                    Example((0, 0), [0]),
                    Example((0, 1), [1]),
                    Example((1,0), [1]),
                    Example((1,1), [0])
                ]
    return examples

def fill_examples_2():
    examples = []
    for i in range(0, 500):
        inputs = np.random.uniform(-1, 1, size=4)
        output = [math.sin(inputs[0] - inputs[1] + inputs[2] - inputs[3])]
        inputs = Example(inputs, output)
        examples.append(inputs)
    return examples

def fill_examples_3():
    with open("letter-recognition.data.txt", "r") as file:
        raw_text = file.readlines()
        examples = []
        for line in raw_text:
            my_letter = line[0]
            let_conv = LetterConverter()
            output_array = let_conv.convert_letter(my_letter)
            examples.append(Example([int(x) / 15.0 for x in line[2:-1].split(',')], output_array))
        return examples

def sigmoid(z):
    if z >= 0:
        return 1 / (1 + np.exp(-z))
    else:
        exp_z = np.exp(z)
        return exp_z / (1 + exp_z)

def sigmoid_derivative(z):
    return z * (1 - z)

def tanh(z):
    return math.tanh(z)

def tanh_derivative(z):
    return 1 - z**2

def linear(z):
    return z

def linear_derivative(z):
    return 1

def softmax(z):
    np_safe_z = np.array(z)
    exp_values = np.exp(np_safe_z - np.max(np_safe_z))
    probabilities = exp_values / np.sum(exp_values)
    return probabilities

def mse(target, index, my_mlp):
    return 0.5 * (target - my_mlp.outputs[index])**2

def cross_entropy_error(target, probabilities):
    return -np.sum(np.array(target) * np.log(probabilities + 1e-12))

def main():
    print("MLP Project Started!")

    # MLP Setting
    # Q1
    # DEFINE MLP
    num_inputs = 2
    num_hidden_units = 12
    num_outputs = 1
    examples = fill_examples_1()
    test_data = examples

    # training parameters
    num_epochs = 25000
    file_title = "results/results_q1.dat"
    f_hidden = sigmoid
    f_prime_hidden = sigmoid_derivative
    f_output = sigmoid
    f_prime_output = sigmoid_derivative
    file_title2 = "results/results_test_q1.dat"
    error_function = mse
    with_early_stopping = True

    #Q3
    # DEFINE MLP
    #num_inputs = 4
    #num_hidden_units = 6
    #num_outputs = 1
    #all_data = fill_examples_2()
    #examples = all_data[:400]
    #test_data = all_data[400:500]

    ## training parameters
    #num_epochs = 2500
    #file_title = "results/results_q2.dat"
    #f_hidden = tanh
    #f_prime_hidden = tanh_derivative
    #f_output = linear
    #f_prime_output = linear_derivative
    #file_title2 = "results/results_test_q2.dat"
    #error_function = mse
    #with_early_stopping = True

    #Q5 - sigmoid
    # DEFINE MLP
    #num_inputs = 16
    #num_hidden_units = 40
    #num_outputs = 26
    #all_data = fill_examples_3()
    #examples = all_data[:16000]
    #test_data = all_data[16000:20000]

    ## training parameters
    #num_epochs = 200
    #file_title = "results/results_q3_sigmoid.dat"
    #f_hidden = tanh
    #f_prime_hidden = tanh_derivative
    #f_output = sigmoid
    #f_prime_output = sigmoid_derivative
    #file_title2 = "results/results_test_q3_sigmoid.dat"
    #error_function = mse
    #with_early_stopping = True

    #Q5 - softmax
    #num_inputs = 16
    #num_hidden_units = 40
    #num_outputs = 26
    #all_data = fill_examples_3()
    #examples = all_data[:16000]
    #test_data = all_data[16000:20000]

    ## training parameters
    #num_epochs = 200
    #file_title = "results/results_q3_softmax.dat"
    #f_hidden = tanh
    #f_prime_hidden = tanh_derivative
    #f_output = sigmoid
    #f_prime_output = sigmoid_derivative
    #file_title2 = "results/results_test_q3_softmax.dat"
    #error_function = softmax
    #with_early_stopping = True

    with open(file_title2, "w"):
        close()

    ### MLP Setup ###
    my_mlp = MLP(num_inputs, num_hidden_units, num_outputs, examples, test_data)
    my_mlp.verify_weight_init()
    my_mlp.weight_attaching()
    my_mlp.verify_weight_attaching()
    train_model(my_mlp, num_epochs, file_title, f_hidden, f_prime_hidden, f_output, f_prime_output, file_title2, error_function, with_early_stopping)
    test_model(my_mlp, f_hidden, f_output, file_title2, num_epochs + 5, error_function)

def train_model(my_mlp, num_epochs, file_title, f_hidden, f_prime_hidden, f_output, f_prime_output, file_title2, error_function, with_early_stopping):
    ### True Start of Back Prop ###
    best_test_error = float('inf')
    epochs_without_improvement = 0
    with open(file_title, "w") as file:
        file.write(Constants.TRAINING_DATA_FILE_HEADER)
        for epoch in range(0, num_epochs):
            random.shuffle(my_mlp.examples)
            total_error = 0
            for ex in range(0, my_mlp.num_examples):
                for h in range(0, my_mlp.num_input_units):
                    my_mlp.outputs[h] = my_mlp.examples[ex].input_of[h]
                target = my_mlp.examples[ex].target

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    # Forward pass
                    my_mlp.get_output(j, my_mlp.get_weighted_sum(j), f_hidden)

                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    # Forward pass
                    weighted_sum = my_mlp.get_weighted_sum(k)
                    if error_function == mse:
                        target_value = target[k - my_mlp.num_input_units - my_mlp.num_hidden_units]
                        my_mlp.get_output(k, weighted_sum, f_output)
                        total_error += mse(target_value, k, my_mlp)
                        my_mlp.deltas[k] = (target_value - my_mlp.outputs[k]) * f_prime_output(my_mlp.outputs[k])

                if error_function == cross_entropy_error:
                    probabilities = np.array(f_output(my_mlp.sum_of_weighted_inputs_array[my_mlp.num_input_units + my_mlp.num_hidden_units:my_mlp.total_nodes]))
                    total_error += cross_entropy_error(target, probabilities)
                    output_deltas = np.array(target) - probabilities

                    # Save array of calculated deltas
                    counter = 0
                    for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                        my_mlp.deltas[k] = output_deltas[counter]
                        counter += 1

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    #Backward pass for hidden unit
                    hidden = my_mlp.nodes_array[j]
                    summer = 0
                    for weight in hidden.weights_forward:
                        summer += (my_mlp.deltas[weight.end_node] * my_mlp.weights[weight.start_node][weight.end_node])
                    my_mlp.deltas[j] = summer * f_prime_hidden(my_mlp.outputs[j])

                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    my_mlp.weight_update(k)

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    my_mlp.weight_update(j)

            average_error = total_error / my_mlp.num_examples
            file.write(f"{epoch} {average_error}\n")
            file.flush()
            print("On Epoch", epoch)
            if (epoch + 1) % 15 == 0:
                new_test_error = test_model(my_mlp, f_hidden, f_output, file_title2, epoch, error_function)
                if with_early_stopping:
                    if new_test_error == 0:
                        print(Constants.SUCCESS_EARLY_STOP_MESSAGE)
                        break
                    if new_test_error < best_test_error:
                        best_test_error = new_test_error
                        epochs_without_improvement = 0
                    else:
                        epochs_without_improvement += 1

                    if epochs_without_improvement >= Constants.MODEL_PATIENCE:
                        print(Constants.FAIL_EARLY_STOP_MESSAGE)
                        break

def test_model(my_mlp, f_hidden, f_output, file_title2, epoch, error_function):
    ### TESTING with Exterior Examples ###
    with open(file_title2, "a") as file:
        print()
        print("### TESTING ###")
        total_error = 0.0
        num_failed_lim_1 = 0
        num_failed_lim_2 = 0
        num_failed_lim_3 = 0
        examples = my_mlp.test_data
        for ex in range(0, len(examples)):
            result_string = "( "
            for h in range(0, my_mlp.num_input_units):
                my_mlp.outputs[h] = examples[ex].input_of[h]
                result_string = result_string + str(examples[ex].input_of[h]) + " "
            result_string += ")"
            target = examples[ex].target

            for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                # Forward pass
                my_mlp.get_output(j, my_mlp.get_weighted_sum(j), f_hidden)

            for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                # Forward pass
                weighted_sum = my_mlp.get_weighted_sum(k)
                if error_function == mse:
                    target_value = target[k - my_mlp.num_input_units - my_mlp.num_hidden_units]
                    my_mlp.get_output(k, weighted_sum, f_output)
                    total_error += mse(target_value, k, my_mlp)

                    if not math.isclose(my_mlp.outputs[k], target_value, abs_tol=Constants.LIMIT_ONE):
                        num_failed_lim_1 += 1
                        num_failed_lim_2 += 1
                        num_failed_lim_3 += 1
                    elif not math.isclose(my_mlp.outputs[k], target_value, abs_tol=Constants.LIMIT_TWO):
                        num_failed_lim_2 += 1
                        num_failed_lim_3 += 1
                    elif not math.isclose(my_mlp.outputs[k], target_value, abs_tol=Constants.LIMIT_THREE):
                        num_failed_lim_3 += 1
            if error_function == cross_entropy_error:
                probabilities = np.array(f_output(my_mlp.sum_of_weighted_inputs_array[my_mlp.num_input_units + my_mlp.num_hidden_units:my_mlp.total_nodes]))
                total_error += cross_entropy_error(target, probabilities)

                for node in range(len(probabilities)):
                    p = probabilities[node]
                    target_value = target[node]
                    if not math.isclose(p, target_value, abs_tol=Constants.LIMIT_ONE):
                        num_failed_lim_1 += 1
                        num_failed_lim_2 += 1
                        num_failed_lim_3 += 1
                    elif not math.isclose(p, target_value, abs_tol=Constants.LIMIT_TWO):
                        num_failed_lim_2 += 1
                        num_failed_lim_3 += 1
                    elif not math.isclose(p, target_value, abs_tol=Constants.LIMIT_THREE):
                        num_failed_lim_3 += 1

        print("Error on Test Set: ", total_error / len(examples))
        file.write(f"{epoch} {total_error / len(examples)} {num_failed_lim_1} {num_failed_lim_2} {num_failed_lim_3}\n")
        file.flush()
        if num_failed_lim_1 == 0 and num_failed_lim_2 == 0 and num_failed_lim_3 == 0:
            return 0
        return total_error / len(examples)

if __name__ == "__main__":
    main()
