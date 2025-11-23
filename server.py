import http.server
import socketserver
import urllib.parse

def matrix_multiply(A, B):
    result = []
    for i in range(len(A)):
        row = []
        for j in range(len(B[0])):
            row.append(sum(A[i][k] * B[k][j] for k in range(len(A[0]))))
        result.append(row)
    return result

def create_weights(patterns):
    n = len(patterns[0])  # Количество нейронов
    m = len(patterns)     # Количество обучающих образов
    weights = [[0] * n for _ in range(n)]  # Инициализация весовой матрицы нулями

    for p in patterns:
        for i in range(n):
            for j in range(n):
                if i != j:
                    weights[i][j] += p[i] * p[j]
    
    for i in range(n):
        for j in range(n):
            weights[i][j] /= m
    
    return weights

def update_neurons(weights, state):
    new_state = []
    for i in range(len(state)):
        sum_input = sum(weights[i][j] * state[j] for j in range(len(state)) if i != j)
        new_state.append(1 if sum_input >= 0 else -1)
    return new_state

def hopfield_recall(weights, corrupted_input, max_iterations=100):
    state = corrupted_input.copy()
    for _ in range(max_iterations):
        new_state = update_neurons(weights, state)
        if new_state == state:
            break
        state = new_state
    return state

class MyHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=UTF-8')  
            self.end_headers()
            with open('index.html', 'r', encoding='utf-8') as file:
                self.wfile.write(file.read().encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length).decode('utf-8')  

        data = urllib.parse.parse_qs(post_data)
        patterns_str = data.get('patterns', [''])[0]
        corrupted_input_str = data.get('corrupted_input', [''])[0]

        try:
            patterns = [list(map(int, row.split())) for row in patterns_str.splitlines()]
            corrupted_input = list(map(int, corrupted_input_str.split()))
        except ValueError:
            self.send_response(400)
            self.end_headers()
            self.wfile.write("Ошибка: Неверный формат данных.".encode('utf-8'))
            return

        weights = create_weights(patterns)

        recalled_pattern = hopfield_recall(weights, corrupted_input)

        response = f"Восстановленный образ: {' '.join(map(str, recalled_pattern))}"
        self.send_response(200)
        self.send_header('Content-type', 'text/html; charset=UTF-8')  
        self.end_headers()
        self.wfile.write(response.encode('utf-8'))

def run(server_class=http.server.HTTPServer, handler_class=MyHandler):
    server_address = ('', 8000)
    httpd = server_class(server_address, handler_class)
    print('Запуск сервера на http://localhost:8000')
    httpd.serve_forever()

if __name__ == '__main__':
    run()
