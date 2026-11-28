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
    exp_values = np.exp(z - np.max(z))
    probabilities = exp_values / np.sum(exp_values)
    return probabilities

def main():
    print("MLP Project Started!")

    # MLP Setting
    # Q1
    #num_inputs = 2
    #num_hidden_units = 12
    #num_outputs = 1
    #file_title = "results2/results_q1.dat"
    #file_title2 = "results2/results_test_q1.dat"
    #examples = fill_examples_1()
    #test_data = examples
    #f_hidden = sigmoid
    #f_prime_hidden = sigmoid_derivative
    #f_output = sigmoid
    #f_prime_output = sigmoid_derivative
    #num_epochs = 20000

    #Q3
    #num_inputs = 4
    #num_hidden_units = 6
    #num_outputs = 1
    #file_title = "results2/results_q2.dat"
    #file_title2 = "results2/results_test_q2.dat"
    #all_data = fill_examples_2()
    #examples = all_data[:400]
    #test_data = all_data[400:500]
    #f_hidden = tanh
    #f_prime_hidden = tanh_derivative
    #f_output = linear
    #f_prime_output = linear_derivative
    #num_epochs = 2500

    #Q5
    num_inputs = 16
    num_hidden_units = 40
    num_outputs = 26
    file_title = "results2/softmax.dat"
    file_title2 = "results2/tests_softmax.dat"
    all_data = fill_examples_3()
    examples = all_data[:16000]
    test_data = all_data[16000:20000]
    f_hidden = tanh
    f_prime_hidden = tanh_derivative
    f_output = sigmoid
    f_prime_output = sigmoid_derivative
    num_epochs = 200

    with open(file_title2, "w"):
        close()

    ### MLP Setup ###
    my_mlp = MLP(num_inputs, num_hidden_units, num_outputs, examples)
    my_mlp.verify_weight_init()
    my_mlp.weight_attaching()
    my_mlp.verify_weight_attaching()
    train_model_using_soft_max_output(my_mlp, num_epochs, file_title, f_hidden, f_prime_hidden, test_data, file_title2)
    test_model_using_softmax(my_mlp, test_data, f_hidden, file_title2, num_epochs + 5)
    #train_model(my_mlp, num_epochs, file_title, f_hidden, f_prime_hidden, f_output, f_prime_output, test_data, file_title2)
    #test_model(my_mlp, test_data, f_hidden, f_output, file_title2, num_epochs + 5)

def train_model_using_soft_max_output(my_mlp, num_epochs, file_title, f_hidden, f_prime_hidden, test_data, file_title2):
    ### True Start of Back Prop ###
    best_test_error = float('inf')
    patience = 3
    epochs_without_improvement = 0
    with open(file_title, "w") as file:
        file.write("Epoch Average_Error\n")
        for epoch in range(0, num_epochs):
            random.shuffle(my_mlp.examples)
            total_error = 0
            for ex in range(0, my_mlp.num_examples):
                for h in range(0, my_mlp.num_input_units):
                    my_mlp.nodes_array[h].output = my_mlp.examples[ex].input_of[h]
                target = my_mlp.examples[ex].target

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    # Forward pass
                    my_mlp.get_weighted_sum(j, f_hidden)

                saved_weighted_sums = []
                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    # Forward pass
                    weighted_sum = my_mlp.weighted_sum(k)
                    saved_weighted_sums.append(weighted_sum)


                #Backward pass for output unit
                probabilities = np.array(softmax(np.array(saved_weighted_sums)))
                total_error += -np.sum(np.array(target) * np.log(probabilities + 1e-12))
                output_deltas = np.array(target) - probabilities
                counter = 0
                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    my_mlp.nodes_array[k].delta = output_deltas[counter]
                    counter += 1

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    #Backward pass for hidden unit
                    hidden = my_mlp.nodes_array[j]
                    summer = 0
                    for weight in hidden.weights_forward:
                        next_node = my_mlp.nodes_array[weight.end_node]
                        summer += (next_node.delta * my_mlp.weights[weight.start_node][weight.end_node])
                    hidden.delta = summer * f_prime_hidden(hidden.output)

                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    output = my_mlp.nodes_array[k]
                    my_mlp.weight_update(output)

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    hidden = my_mlp.nodes_array[j]
                    my_mlp.weight_update(hidden)

            average_error = total_error / my_mlp.num_examples
            file.write(f"{epoch} {average_error}\n")
            file.flush()
            print("On Epoch", epoch)
            if (epoch + 1) % 15 == 0:
                new_test_error = test_model_using_softmax(my_mlp, test_data, f_hidden, file_title2, epoch)
                if new_test_error == 0:
                    print("No fails on test set for all 3 limits!")
                    print("Early stopping!")
                    break
            #    if new_test_error < best_test_error:
            #        best_test_error = new_test_error
            #        epochs_without_improvement = 0
            #    else:
            #        epochs_without_improvement += 1

            #    if epochs_without_improvement >= patience:
            #        print("Early stopping!")
            #        break

def train_model(my_mlp, num_epochs, file_title, f_hidden, f_prime_hidden, f_output, f_prime_output, test_data, file_title2):
    ### True Start of Back Prop ###
    best_test_error = float('inf')
    patience = 3
    epochs_without_improvement = 0
    with open(file_title, "w") as file:
        file.write("Epoch Average_Error\n")
        for epoch in range(0, num_epochs):
            random.shuffle(my_mlp.examples)
            total_error = 0
            for ex in range(0, my_mlp.num_examples):
                for h in range(0, my_mlp.num_input_units):
                    my_mlp.nodes_array[h].output = my_mlp.examples[ex].input_of[h]
                target = my_mlp.examples[ex].target

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    # Forward pass
                    my_mlp.get_weighted_sum(j, f_hidden)

                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    # Forward pass
                    output = my_mlp.get_weighted_sum(k, f_output)
                    #print("The Result after example", ex, "epoch", epoch, "was", output.output)
                    total_error += 0.5 * (target[k - my_mlp.num_input_units - my_mlp.num_hidden_units] - output.output)**2
                    #Backward pass for output unit
                    output.delta = (target[k - my_mlp.num_input_units - my_mlp.num_hidden_units] - output.output) * f_prime_output(output.output)

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    #Backward pass for hidden unit
                    hidden = my_mlp.nodes_array[j]
                    summer = 0
                    for weight in hidden.weights_forward:
                        next_node = my_mlp.nodes_array[weight.end_node]
                        summer += (next_node.delta * my_mlp.weights[weight.start_node][weight.end_node])
                    hidden.delta = summer * f_prime_hidden(hidden.output)

                for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                    output = my_mlp.nodes_array[k]
                    my_mlp.weight_update(output)

                for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                    hidden = my_mlp.nodes_array[j]
                    my_mlp.weight_update(hidden)

            average_error = total_error / my_mlp.num_examples
            file.write(f"{epoch} {average_error}\n")
            file.flush()
            print("On Epoch", epoch)
            if (epoch + 1) % 15 == 0:
                new_test_error = test_model(my_mlp, test_data, f_hidden, f_output, file_title2, epoch)
                if new_test_error == 0:
                    print("No fails on test set for all 3 limits!")
                    print("Early stopping!")
                    break
            #    if new_test_error < best_test_error:
            #        best_test_error = new_test_error
            #        epochs_without_improvement = 0
            #    else:
            #        epochs_without_improvement += 1

            #    if epochs_without_improvement >= patience:
            #        print("Early stopping!")
            #        break

def test_model_using_softmax(my_mlp, examples, f_hidden, file_title2, epoch):
    ### TESTING with Exterior Examples ###
    with open(file_title2, "a") as file:
        print()
        print("### TESTING ###")
        total_error = 0.0
        num_failed_lim_1 = 0
        num_failed_lim_2 = 0
        num_failed_lim_3 = 0
        for ex in range(0, len(examples)):
            result_string = "( "
            for h in range(0, my_mlp.num_input_units):
                my_mlp.nodes_array[h].output = examples[ex].input_of[h]
                result_string = result_string + str(examples[ex].input_of[h]) + " "
            result_string += ")"
            target = examples[ex].target

            for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                # Forward pass
                my_mlp.get_weighted_sum(j, f_hidden)

            saved_weighted_sums = []
            for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                # Forward pass
                weighted_sum = my_mlp.weighted_sum(k)
                saved_weighted_sums.append(weighted_sum)

            #Backward pass for output unit
            probabilities = np.array(softmax(np.array(saved_weighted_sums)))
            total_error += -np.sum(np.array(target) * np.log(probabilities + 1e-12))

            for idx in range(len(probabilities)):
                p = probabilities[idx]
                target_value = target[idx]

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


def test_model(my_mlp, examples, f_hidden, f_output, file_title2, epoch):
    ### TESTING with Exterior Examples ###
    with open(file_title2, "a") as file:
        print()
        print("### TESTING ###")
        total_error = 0.0
        num_failed_lim_1 = 0
        num_failed_lim_2 = 0
        num_failed_lim_3 = 0
        for ex in range(0, len(examples)):
            result_string = "( "
            for h in range(0, my_mlp.num_input_units):
                my_mlp.nodes_array[h].output = examples[ex].input_of[h]
                result_string = result_string + str(examples[ex].input_of[h]) + " "
            result_string += ")"
            target = examples[ex].target

            for j in range(my_mlp.num_input_units, my_mlp.num_input_units + my_mlp.num_hidden_units):
                # Forward pass
                my_mlp.get_weighted_sum(j, f_hidden)

            for k in range(my_mlp.num_input_units + my_mlp.num_hidden_units, my_mlp.total_nodes):
                # Forward pass
                target_value = target[k - my_mlp.num_input_units - my_mlp.num_hidden_units]
                output = my_mlp.get_weighted_sum(k, f_output)
                total_error += 0.5 * (target_value - output.output)**2

                if not math.isclose(output.output, target_value, abs_tol= Constants.LIMIT_ONE):
                    num_failed_lim_1 += 1
                    num_failed_lim_2 += 1
                    num_failed_lim_3 += 1
                elif not math.isclose(output.output, target_value, abs_tol= Constants.LIMIT_TWO):
                    num_failed_lim_2 += 1
                    num_failed_lim_3 += 1
                elif not math.isclose(output.output, target_value, abs_tol= Constants.LIMIT_THREE):
                    num_failed_lim_3 += 1
        print("Error on Test Set: ", total_error / len(examples))
        file.write(f"{epoch} {total_error / len(examples)} {num_failed_lim_1} {num_failed_lim_2} {num_failed_lim_3}\n")
        file.flush()
        if num_failed_lim_1 == 0 and num_failed_lim_2 == 0 and num_failed_lim_3 == 0:
            return 0
        return total_error / len(examples)

if __name__ == "__main__":
    main()
