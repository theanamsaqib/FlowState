import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ResponsiveContainer,
} from "recharts";

function FocusGraph({ data }) {
  const chartData = data.map(
    (value, index) => ({
      time: index + 1,
      focus: Number(value),
    })
  );
console.log(
  JSON.stringify(chartData, null, 2)
);
  return (
    <div
      style={{
        width: "640px",
        height: "300px",
        background: "black",
        padding: "20px",
        borderRadius: "12px",
        marginTop: "20px",
      }}
    >
      <h3
        style={{
          color: "white",
          marginBottom: "20px",
        }}
      >
        Focus Trend
      </h3>

      <ResponsiveContainer
        width={600}
        height={250}
      >
        <LineChart data={chartData}>
            <CartesianGrid stroke="#444" />

            <XAxis
                dataKey="time"
                stroke="white"
            />

            <YAxis
                domain={[0, 100]}
                stroke="white"
            />

            <Tooltip />

            <Line
                type="monotone"
                dataKey="focus"
                stroke="yellow"
                strokeWidth={1}
                dot={false}
                connectNulls={true}
                isAnimationActive={false}
            />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export default FocusGraph;